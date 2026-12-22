"use strict";

globalThis.BGA = (() => {
  const { variants, models, logProb, version, build } = globalThis.BGA_MODEL;
  const { reference } = globalThis.BGA_MODEL;
  const sites = new Map();
  const markers = variants.map((id, index) => {
    const [chrom, pos, ref, alt] = id.split(":");
    sites.set(chrom + ":" + pos, index);
    return { chrom, pos, ref, alt };
  });
  const groups = models["5"].labels;
  const crcs = Uint32Array.from({length: 256}, (_, value) => {
    for (let bit = 0; bit < 8; bit++) {
      value = (value >>> 1) ^ (value & 1 ? 0xedb88320 : 0);
    }
    return value;
  });

  function crc32(bytes) {
    let crc = -1;
    for (const byte of bytes) crc = (crc >>> 8) ^ crcs[(crc ^ byte) & 255];
    return (crc ^ -1) >>> 0;
  }

  // VCF.bgz consists of independently compressed gzip members. Decode one
  // block at a time, including the empty terminator, and check its trailer.
  async function* bgzf(chunks) {
    let rest = new Uint8Array();
    for await (const chunk of chunks) {
      const bytes = new Uint8Array(rest.length + chunk.length);
      bytes.set(rest);
      bytes.set(chunk, rest.length);
      const view = new DataView(bytes.buffer);
      let offset = 0;
      while (offset + 18 <= bytes.length) {
        const length = view.getUint16(offset + 16, true) + 1;
        if (length < 26 || view.getUint16(offset, true) !== 0x8b1f ||
            view.getUint16(offset + 12, true) !== 0x4342) {
          throw new Error("Khối BGZF không hợp lệ.");
        }
        if (offset + length > bytes.length) break;
        const block = bytes.subarray(offset, offset + length);
        offset += length;
        const size = view.getUint32(offset - 4, true);
        if (size > 65536) throw new Error("Kích thước khối BGZF không hợp lệ.");
        const data = fflate.gunzipSync(block, { out: new Uint8Array(size) });
        if (size !== data.length || crc32(data) !== view.getUint32(offset - 8, true)) {
          throw new Error("Khối BGZF bị hỏng.");
        }
        yield data;
      }
      rest = bytes.slice(offset);
    }
    if (rest.length) throw new Error("Thiếu dữ liệu cuối tệp BGZF.");
  }

  async function* streamChunks(stream) {
    const reader = stream.getReader();
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        yield value;
      }
    } finally {
      await reader.cancel().catch(() => {});
    }
  }

  async function* lines(file, progress, signal) {
    const head = new Uint8Array(await file.slice(0, 18).arrayBuffer());
    const compressed = head[0] === 31 && head[1] === 139;
    if (/\.(?:gz|bgz|bgzf)$/i.test(file.name) && !compressed) {
      throw new Error("Tệp nén không có tiêu đề gzip hợp lệ. Hãy kiểm tra tệp gốc.");
    }
    let consumed = 0;
    const stream = file.stream().pipeThrough(new TransformStream({
      transform(chunk, controller) {
        consumed += chunk.length;
        controller.enqueue(chunk);
      }
    }));
    let chunks;
    if (compressed && head[3] & 4 && head[12] === 66 && head[13] === 67) {
      chunks = bgzf(streamChunks(stream));
    } else if (compressed) {
      if (!globalThis.DecompressionStream) throw new Error("Hãy giải nén tệp trước khi mở trên trình duyệt này.");
      chunks = streamChunks(stream.pipeThrough(new DecompressionStream("gzip")));
    } else {
      chunks = streamChunks(stream);
    }
    const decoder = new TextDecoder("utf-8", { fatal: true });
    let rest = "";
    let lastYield = 0;
    try {
      for await (const chunk of chunks) {
        signal.throwIfAborted();
        const text = rest + decoder.decode(chunk, { stream: true });
        if (text.includes("\0")) throw new Error("Tệp có dữ liệu nhị phân. Hãy chọn VCF hoặc bảng SNP dạng văn bản.");
        let start = 0;
        let end;
        while ((end = text.indexOf("\n", start)) !== -1) {
          yield text.slice(start, end).replace(/\r$/, "");
          start = end + 1;
        }
        rest = text.slice(start);
        if (rest.length > 16 * 1024 * 1024) throw new Error("Một dòng dài quá 16 MB. Hãy tách VCF theo mẫu.");
        if (performance.now() - lastYield > 55) {
          progress(consumed);
          await new Promise(resolve => setTimeout(resolve, 0));
          lastYield = performance.now();
        }
      }
      rest += decoder.decode();
    } catch (error) {
      if (error.name === "AbortError") throw error;
      if (compressed) throw new Error("Không đọc được tệp nén. Hãy kiểm tra tính toàn vẹn hoặc thử tệp đã giải nén.");
      if (error instanceof TypeError) throw new Error("Hãy lưu bảng dữ liệu dạng văn bản UTF-8 rồi thử lại.");
      throw error;
    }
    if (rest) yield rest.replace(/\r$/, "");
  }

  function position(chrom, pos) {
    return chrom.replace(/^chr/i, "").replace(/^0+/, "") + ":" + pos;
  }

  function genotype(value, ref, alt, altIndex = 1) {
    if (!value) return -1;
    const call = value.toUpperCase();
    const gt = /^(\d+)[/|](\d+)$/.exec(call);
    if (gt) {
      const pair = [Number(gt[1]), Number(gt[2])];
      if (pair.some(code => code !== 0 && code !== altIndex)) return -1;
      return Number(pair[0] === altIndex) + Number(pair[1] === altIndex);
    }
    const bases = /^([ACGT])[/|]?([ACGT])$/.exec(call);
    if (!bases || ![ref, alt].includes(bases[1]) || ![ref, alt].includes(bases[2])) return -1;
    return Number(bases[1] === alt) + Number(bases[2] === alt);
  }

  function parseVCF(line, column, record, lookup, markerAt) {
    const first = line.indexOf("\t");
    const second = line.indexOf("\t", first + 1);
    if (first <= 0 || second < 0) throw new Error("Dòng VCF thiếu cột. Các cột cần phân tách bằng tab.");
    const site = lookup(line.slice(0, first), line.slice(first + 1, second));
    if (site === undefined) return;
    const fields = line.split("\t", column < 0 ? 8 : column + 1);
    if (column >= 0 && !fields[column]) throw new Error("VCF thiếu cột dữ liệu của mẫu đã chọn.");
    const { ref, alt } = markerAt(site);
    const altIndex = fields[4].toUpperCase().split(",").indexOf(alt) + 1;
    if (fields[3].toUpperCase() !== ref || !altIndex) return record(site, -1, "allele");
    if (![".", "PASS"].includes(fields[6])) return record(site, -1, "filter");
    if (column < 0) return record(site, -1);
    const gtIndex = fields[8].split(":").indexOf("GT");
    const gt = fields[column].split(":")[gtIndex];
    record(site, genotype(gt, ref, alt, altIndex));
  }

  function tableParser(header, lookup, markerAt) {
    const separator = ["\t", ",", ";"].find(char => header.includes(char)) || /\s+/;
    const split = line => (typeof separator === "string" ? line : line.trim())
      .split(separator).map(cell => cell.trim().replace(/^"|"$/g, ""));
    const labels = split(header).map(value => value.toLowerCase().replace(/[_ #.-]/g, ""));
    const find = (...names) => labels.findIndex(label => names.includes(label));
    const id = find("variantid", "vcfid", "snp", "id", "marker");
    const chr = find("chrom", "chr", "chromosome");
    const pos = find("pos", "position", "bp");
    const ref = find("ref", "reference");
    const alt = find("alt", "alternate");
    const gt = find("gt", "genotype", "call", "dosage", "altdosage");
    const sample = find("sample", "sampleid", "iid");
    const coords = chr >= 0 && pos >= 0;
    if (id < 0 && !coords) {
      throw new Error("Cần tọa độ GRCh38 (CHROM và POS hoặc VariantID). Nếu chỉ có rsID, hãy thêm tọa độ.");
    }
    if ((ref < 0) !== (alt < 0)) throw new Error("Bảng SNP cần có đủ cặp cột REF và ALT.");
    let sampleID;
    return (line, record) => {
      const cells = split(line);
      if (cells.length !== labels.length) throw new Error("Số cột trong bảng SNP khác dòng tiêu đề.");
      if (sample >= 0) {
        if (!cells[sample] || (sampleID !== undefined && cells[sample] !== sampleID)) {
          throw new Error("Bảng SNP cần chứa đúng một mẫu. Hãy tách bảng theo mã mẫu.");
        }
        sampleID = cells[sample];
      }
      const key = cells[id]?.toUpperCase().replace(/^CHR/, "").split(":") || [];
      if (!coords && key.length !== 4) throw new Error("VariantID cần có dạng CHROM:POS:REF:ALT. Nếu chỉ có rsID, hãy bổ sung tọa độ GRCh38.");
      const site = coords ? lookup(cells[chr], cells[pos]) : lookup(key[0], key[1]);
      if (site === undefined) return;
      const marker = markerAt(site);
      if (key.length === 4 && (position(key[0], key[1]) !== marker.chrom + ":" + marker.pos || key[2] !== marker.ref || key[3] !== marker.alt)) {
        return record(site, -1, "allele");
      }
      if (ref >= 0 && (marker.ref !== cells[ref].toUpperCase() || marker.alt !== cells[alt].toUpperCase())) {
        return record(site, -1, "allele");
      }
      if (gt < 0) return record(site, -1);
      const value = cells[gt];
      if (ref < 0 && key.length !== 4 && /^\d/.test(value)) {
        throw new Error("Kiểu gen dạng số cần REF và ALT để xác định đúng allele. Hãy dùng mẫu CSV.");
      }
      const dose = /^[012](?:\.0+)?$/.test(value) ? Number(value) : genotype(value, marker.ref, marker.alt);
      record(site, dose);
    };
  }

  function checkBuild(line) {
    const match = /(?:GRCh[ _-]?|hg|build[ _:=-]*)(\d{2})(?!\d)/i.exec(line);
    if ((match && match[1] !== "38") || /(?:hs37d5|b37\b|T2T|CHM13)/i.test(line)) {
      throw new Error("Tệp dùng hệ tọa độ khác GRCh38 (hg38). Hãy chuyển tọa độ trước khi phân tích.");
    }
    const chr1 = /^##contig=<ID=(?:chr)?1,.*?length=(\d+)/i.exec(line);
    if (chr1 && chr1[1] !== "248956422") throw new Error("Chiều dài nhiễm sắc thể 1 khác GRCh38. Kiểm tra lại hệ gen tham chiếu.");
    return Boolean(match || chr1);
  }

  const population = models["26"].labels;
  const groupsByName = groups.map(group => models[group].labels.map(label => population.indexOf(label)));
  const counts = Uint8Array.from(atob(reference.counts), c => c.charCodeAt(0));
  if (counts.length !== markers.length * population.length * 3) {
    throw new Error("Bảng thống kê SNP không khớp mô hình.");
  }

  function best(key, scores, count, ranking = false) {
    const model = models[key];
    const order = model.labels.map((label, i) => ({ label, score: scores[i] + model.prior[i] }));
    order.sort((a, b) => b.score - a.score);
    const result = { count, label: order[0].label };
    if (ranking) {
      result.top = order.slice(0, 3).map(row => row.label);
      result.tied = order[0].score - order[1].score < 1e-10;
    }
    return result;
  }

  function locked(key, calls) {
    const model = models[key];
    const scores = model.labels.map(() => 0);
    for (let j = 0; j < model.sites.length; j++) {
      const dose = calls[model.sites[j]];
      if (dose !== 0 && dose !== 1 && dose !== 2) return null;
      const start = j * scores.length * 3;
      for (let c = 0; c < scores.length; c++) {
        scores[c] += logProb[model.coeff[start + c * 3 + dose]];
      }
    }
    return best(key, scores, model.sites.length);
  }

  // Tính lại trên đúng các SNP có kiểu gen của mẫu. Mọi tầng dùng chung các vị trí này.
  function flexible(calls, active, extra) {
    const size = active.size;
    const alpha = 0.3;
    const groupScores = groups.map(() => 0);
    const scores = population.map(() => 0);
    for (const site of active) {
      const dose = calls[site];
      const external = site >= variants.length;
      const data = external ? extra[site - variants.length].counts : counts;
      const offset = external ? 0 : site * population.length;
      for (const [g, members] of groupsByName.entries()) {
        let total = 0;
        let hits = 0;
        for (const c of members) {
          const base = (offset + c) * 3;
          const n = data[base] + data[base + 1] + data[base + 2];
          const match = data[base + dose];
          scores[c] += Math.log((match + alpha) / (n + 3 * alpha));
          total += n;
          hits += match;
        }
        groupScores[g] += Math.log((hits + alpha) / (total + 3 * alpha));
      }
    }
    const group = best("5", groupScores, size, true);
    const direct = best("26", scores, size, true);
    const local = groupsByName[groups.indexOf(group.label)].map(c => scores[c]);
    const routed = group.tied ? null : best(group.label, local, size, true);
    return { mode: "flexible", alpha, referenceVersion: reference.version, group, direct, routed };
  }

  function classify(calls, extra = []) {
    const active = new Set();
    for (let i = 0; i < Math.min(calls.length, markers.length + extra.length); i++) {
      if (calls[i] === 0 || calls[i] === 1 || calls[i] === 2) active.add(i);
    }
    if (!active.size) {
      return { mode: "empty", group: { count: 0, label: null }, direct: { count: 0, label: null }, routed: null };
    }
    const group = locked("5", calls);
    const direct = locked("26", calls);
    const routed = group && locked(group.label, calls);
    if (group && direct && routed) return { mode: "locked", group, direct, routed };
    return flexible(calls, active, extra);
  }

  function panelTemplate(ids) {
    const rows = Array.from(ids, id => id.replaceAll(":", ",") + ",");
    return new File([["CHROM,POS,REF,ALT,Dosage", ...rows].join("\n") + "\n"], "panel_GRCh38.csv", {type: "text/csv"});
  }

  async function analyze(files, options) {
    const { signal, chooseSample, onProgress, resolveSites, onPanel, scope } = options;
    const extra = options.extra || scope?.extra || [];
    const additional = new Map(extra.map((entry, i) => [entry.chrom + ":" + entry.pos, variants.length + i]));
    const calls = new Int8Array(variants.length + extra.length).fill(-1);
    const markerAt = i => i < variants.length ? markers[i] : extra[i - variants.length];
    const idAt = i => i < variants.length ? variants[i] : extra[i - variants.length].id;
    const possible = new Set();
    const pending = new Set();
    let wholeGenome = false;
    function lookup(chrom, pos) {
      const key = position(chrom, pos);
      const index = sites.get(key) ?? additional.get(key);
      if (index !== undefined) return !scope || scope.ids.has(idAt(index)) ? index : undefined;
      if (scope || options.extra || !resolveSites || wholeGenome) return;
      if (/^(?:[1-9]|1\d|2[0-2]):[1-9]\d{0,8}$/.test(key) && Number(pos) <= 250000000) {
        pending.add(key);
        // Giữ bộ nhớ có giới hạn khi đọc VCF toàn hệ gen.
        if (pending.size > 20000 && vcfName.test(files[0].name) && !panelOnly) {
          wholeGenome = true;
          pending.clear();
        }
      }
    }
    const stats = { rows: 0, matched: 0, allele: 0, filter: 0, missing: 0, duplicates: 0 };
    function record(site, dose, reason = "missing") {
      if (reason === "missing") possible.add(site);
      if (dose < 0) {
        stats[reason]++;
      } else if (calls[site] < 0) {
        calls[site] = dose;
        stats.matched++;
      } else if (calls[site] !== dose) {
        throw new Error("Hai kiểu gen khác nhau tại " + idAt(site) + ". Hãy kiểm tra các dòng trùng và mã mẫu.");
      } else {
        stats.duplicates++;
      }
    }
    const vcfName = /\.vcf(?:\.(?:gz|bgz|bgzf))?$/i;
    const total = files.reduce((sum, file) => sum + file.size, 0);
    if (files.length > 1 && !files.every(file => vcfName.test(file.name))) {
      throw new Error("Hãy chọn một bảng SNP hoặc nhiều VCF của cùng một mẫu.");
    }
    let completed = 0;
    let chosen = options.chosen ?? null;
    let panelOnly = false;
    let confirmed = true;
    for (const file of files) {
      if (!file.size) throw new Error("Tệp trống. Hãy chọn tệp có kiểu gen.");
      if (!vcfName.test(file.name) && !/\.(?:csv|txt|tsv|snp)$/i.test(file.name)) {
        throw new Error("Hãy chọn tệp VCF, VCF.GZ hoặc bảng SNP dạng CSV, TSV, TXT.");
      }
      let parse = null;
      let declared = false;
      let rows = 0;
      const progress = bytes => onProgress((completed + bytes) / total, stats);
      for await (const line of lines(file, progress, signal)) {
        if (!line.trim()) continue;
        if (!parse) {
          if (/^##(?:reference|assembly|contig|genome|build)\b/i.test(line) ||
              /^#(?!#|CHROM\b).*\b(?:build[ _:=-]*\d{2}|GRCh[ _-]?\d{2}|hg\d{2}|T2T|CHM13|hs37d5|b37)(?!\d)/i.test(line)) {
            declared = checkBuild(line) || declared;
            continue;
          }
          if (/^#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO(?:\t|$)/.test(line)) {
            const fields = line.split("\t");
            const samples = fields.slice(9);
            if (fields.length === 8) {
              if (files.length !== 1) throw new Error("Chọn riêng danh sách vị trí trước, sau đó chọn VCF của mẫu.");
              panelOnly = true;
              parse = (value, save) => parseVCF(value, -1, save, lookup, markerAt);
              continue;
            }
            if (!samples.length || fields[8] !== "FORMAT") throw new Error("Kiểm tra cột FORMAT và mã mẫu của VCF.");
            if (samples.some(s => !s) || new Set(samples).size !== samples.length) throw new Error("VCF có tên mẫu trống hoặc trùng.");
            if (chosen === null) chosen = samples.length === 1 ? samples[0] : await chooseSample(samples);
            signal.throwIfAborted();
            const column = samples.indexOf(chosen) + 9;
            if (column < 9) throw new Error("Các VCF cần cùng chứa mẫu đã chọn.");
            parse = (value, save) => parseVCF(value, column, save, lookup, markerAt);
          } else if (/^#\s*(?:rsid|chrom|variant_?id)\b/i.test(line) && !vcfName.test(file.name)) {
            parse = tableParser(line.replace(/^#\s*/, ""), lookup, markerAt);
          } else if (!line.startsWith("#")) {
            if (vcfName.test(file.name)) throw new Error("Thiếu tiêu đề #CHROM và tên mẫu trong VCF.");
            if (/^(?:chr)?\d+:\d+:[ACGT]:[ACGT]$/i.test(line.trim())) {
              parse = tableParser("VariantID", lookup, markerAt);
              parse(line, record);
              rows++;
              stats.rows++;
            } else {
              parse = tableParser(line, lookup, markerAt);
            }
          }
        } else if (!line.startsWith("#")) {
          if (/^(?:track|browser)\s/.test(line)) continue;
          parse(line, record);
          rows++;
          stats.rows++;
        } else if (/^#CHROM\t/.test(line)) {
          throw new Error("VCF có nhiều tiêu đề. Hãy mở từng tệp riêng.");
        }
      }
      if (!parse || !rows) throw new Error("Không tìm thấy dữ liệu kiểu gen sau dòng tiêu đề.");
      completed += file.size;
      confirmed = confirmed && declared;
    }
    signal.throwIfAborted();
    const prediction = classify(calls, extra);
    if (pending.size && prediction.mode !== "locked") {
      const coordinates = Array.from(pending, key => key.split(":").map(Number));
      const found = [];
      const occupied = new Set();
      const ambiguous = new Set();
      for (let start = 0; start < coordinates.length; start += 2000) {
        signal.throwIfAborted();
        const rows = await resolveSites(coordinates.slice(start, start + 2000), start, coordinates.length);
        for (const [id, encoded] of Object.entries(rows)) {
          const [chrom, pos, ref, alt] = id.split(":");
          const key = chrom + ":" + pos;
          if (!pending.has(key) || !/^[ACGT]$/.test(ref) || !/^[ACGT]$/.test(alt)) continue;
          if (occupied.has(key)) ambiguous.add(key);
          occupied.add(key);
          const counts = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
          if (counts.length !== population.length * 3) throw new Error("Bảng thống kê kiểu gen không hợp lệ.");
          found.push({ id, chrom, pos, ref, alt, counts });
        }
      }
      const usable = found.filter(row => !ambiguous.has(row.chrom + ":" + row.pos));
      if (usable.length) return analyze(files, { ...options, extra: usable, chosen });
    }
    if (!stats.matched && possible.size && !scope) {
      const ids = new Set(Array.from(possible, idAt));
      onPanel?.({ ids, extra, confirmed });
    }
    return {
      version, build, confirmed: confirmed && (scope?.confirmed ?? true), stats, ...prediction,
      positions: possible.size, selectedPanelSize: scope?.ids.size || null,
      extraUsed: calls.subarray(variants.length).reduce((n, dose) => n + (dose >= 0), 0),
      wholeGenome
    };
  }

  // Independent draws from the published model parameters produce a repeatable
  // illustration. No sample from the research cohort is embedded in the page.
  function example(format) {
    let seed = 7147;
    const calls = new Array(variants.length);
    for (const key of ["5", "26", ...groups]) {
      const model = models[key];
      const label = key === "5" ? "EAS" : model.labels.includes("KHV") ? "KHV" : model.labels[0];
      const column = model.labels.indexOf(label);
      model.sites.forEach((site, j) => {
        if (calls[site] !== undefined) return;
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        const uniform = seed / 4294967296;
        const base = (j * model.labels.length + column) * 3;
        const p0 = Math.exp(logProb[model.coeff[base]]);
        const p1 = Math.exp(logProb[model.coeff[base + 1]]);
        calls[site] = uniform < p0 ? 0 : uniform < p0 + p1 ? 1 : 2;
      });
    }
    const order = markers.map((_, i) => i).sort((a, b) => markers[a].chrom - markers[b].chrom || markers[a].pos - markers[b].pos);
    if (format === "small") {
      const rows = order.filter((_, i) => i % 113 === 0).map(i => variants[i] + "," + calls[i]);
      return new File(["VariantID,Dosage\n" + rows.join("\n") + "\n"], "mo_phong_panel_nho.csv", {type: "text/csv"});
    }
    const vcf = format === "vcf";
    const header = vcf ? '##fileformat=VCFv4.2\n##reference=GRCh38\n##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tMO_PHONG' : "CHROM,POS,REF,ALT,Dosage";
    const rows = order.map(i => {
      const { chrom, pos, ref, alt } = markers[i];
      if (vcf) return [chrom, pos, ".", ref, alt, ".", "PASS", ".", "GT", ["0/0", "0/1", "1/1"][calls[i]]].join("\t");
      return [chrom, pos, ref, alt, format === "blank" ? "" : calls[i]].join(",");
    });
    return new File([header + "\n" + rows.join("\n") + "\n"], format === "blank" ? "panel_GRCh38.csv" : "mo_phong_GRCh38." + format, { type: "text/plain" });
  }

  return { analyze, classify, example, panelTemplate, groups, panelSize: variants.length };
})();
