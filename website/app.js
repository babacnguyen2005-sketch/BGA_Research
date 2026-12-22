"use strict";

const regions = {
  AFR: "Châu Phi",
  AMR: "Châu Mỹ",
  EAS: "Đông Á",
  EUR: "Châu Âu",
  SAS: "Nam Á"
};
const populations = {
  ACB: "Người Caribe gốc Phi tại Barbados",
  ASW: "Người gốc Phi ở Tây Nam Hoa Kỳ",
  ESN: "Người Esan tại Nigeria",
  GWD: "Người Gambia ở miền Tây Gambia",
  LWK: "Người Luhya tại Webuye, Kenya",
  MSL: "Người Mende tại Sierra Leone",
  YRI: "Người Yoruba tại Ibadan, Nigeria",
  CLM: "Người Colombia tại Medellín",
  MXL: "Người gốc Mexico tại Los Angeles, Hoa Kỳ",
  PEL: "Người Peru tại Lima",
  PUR: "Người Puerto Rico tại Puerto Rico",
  CDX: "Người Dai tại Tây Song Bản Nạp, Trung Quốc",
  CHB: "Người Hán tại Bắc Kinh, Trung Quốc",
  CHS: "Người Hán ở miền Nam Trung Quốc",
  JPT: "Người Nhật tại Tokyo, Nhật Bản",
  KHV: "Người Kinh tại TP. Hồ Chí Minh, Việt Nam",
  CEU: "Cư dân Utah có tổ tiên Bắc và Tây Âu",
  FIN: "Người Phần Lan tại Phần Lan",
  GBR: "Người Anh tại Anh và Scotland",
  IBS: "Người Iberia tại Tây Ban Nha",
  TSI: "Người Toscana tại Ý",
  BEB: "Người Bengal tại Bangladesh",
  GIH: "Người Gujarati gốc Ấn tại Houston, Hoa Kỳ",
  ITU: "Người Telugu gốc Ấn tại Vương quốc Anh",
  PJL: "Người Punjab tại Lahore, Pakistan",
  STU: "Người Tamil gốc Sri Lanka tại Vương quốc Anh"
};

const byId = id => document.getElementById(id);
const format = value => value.toLocaleString("vi-VN");
const pageNames = ["phan-tich", "quan-the", "phuong-phap"];
let controller = null;
let report = null;
let panel = null;
const localData = document.documentElement.dataset.local === "true" && location.hostname === "127.0.0.1";
if (localData) {
  byId("lookup-note").textContent = "Bản này tra thêm vị trí ngoài 6.722 SNP có sẵn từ dữ liệu huấn luyện trên máy. Chỉ số nhiễm sắc thể và tọa độ được chuyển đến chương trình cục bộ. Cần SNP hai allele trên nhiễm sắc thể 1–22.";
}

async function resolveSites(coordinates, offset, total) {
  byId("progress-text").textContent = "Đang tra tọa độ trên máy · " + format(total) + " vị trí";
  byId("progress").value = offset / total;
  const response = await fetch("/reference", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(coordinates), signal: controller.signal, cache: "no-store"
  });
  if (!response.ok) throw new Error("Không tra được tọa độ mới. Hãy kiểm tra dữ liệu VCF gốc và bcftools trên máy.");
  return response.json();
}

function make(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function icon(name, color) {
  const tile = make("span", undefined, "tile " + color);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#" + name);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  tile.append(svg);
  return tile;
}

function navigate() {
  const slug = location.hash.slice(1);
  const active = pageNames.includes(slug) ? slug : "phan-tich";
  for (const id of pageNames) byId(id).hidden = id !== active;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === "#" + active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", navigate);
navigate();

function normalized(value) {
  return value.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/đ/g, "d");
}

function showPopulations() {
  const query = normalized(byId("search-pop").value.trim());
  const list = byId("population-list");
  list.replaceChildren();
  for (const group of BGA.groups) {
    const title = regions[group];
    const rows = make("dl");
    for (const code of BGA_MODEL.models[group].labels) {
      const term = [code, populations[code], group, title].join(" ");
      if (!normalized(term).includes(query)) continue;
      const row = make("div");
      row.append(make("dt", code), make("dd", populations[code]));
      rows.append(row);
    }
    if (rows.children.length) {
      const section = make("article", undefined, "panel");
      const heading = make("h2", title);
      heading.prepend(make("span", group));
      section.append(heading, rows);
      list.append(section);
    }
  }
  byId("empty-pop").hidden = list.children.length > 0;
}
byId("search-pop").addEventListener("input", showPopulations);
showPopulations();

function download(blob, name) {
  const url = URL.createObjectURL(blob);
  const link = make("a");
  link.download = name;
  link.href = url;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

for (const button of document.querySelectorAll("[data-guide]")) {
  button.addEventListener("click", async () => {
    byId("snippet").textContent = (await BGA.example("csv").text()).split("\n").slice(0, 4).join("\n");
    byId("guide").showModal();
    byId("guide").scrollTop = 0;
  });
}
for (const button of document.querySelectorAll("[data-close]")) {
  button.addEventListener("click", () => button.closest("dialog").close());
}
for (const button of document.querySelectorAll("[data-download]")) {
  button.addEventListener("click", () => {
    const file = BGA.example(button.dataset.download);
    download(file, file.name);
  });
}

function chooseSample(ids) {
  const modal = byId("samples");
  const select = byId("sample-id");
  select.replaceChildren(...ids.map(id => new Option(id, id)));
  modal.returnValue = "";
  modal.showModal();
  return new Promise(resolve => {
    modal.addEventListener("close", () => {
      if (modal.returnValue !== "selected") controller.abort();
      const value = select.value;
      select.replaceChildren();
      resolve(value);
    }, {once: true});
  });
}
byId("confirm-sample").addEventListener("click", () => byId("samples").close("selected"));

function state(id) {
  for (const key of ["waiting", "reading", "failure"]) byId(key).hidden = key !== id;
  byId("drop").classList.toggle("busy", id !== "waiting");
}

function resultCard(title, symbol, color, result, labels) {
  const card = make("article", undefined, "panel result-card");
  const heading = make("h3", title);
  heading.prepend(icon(symbol, color));
  card.append(heading);
  if (result?.tied) {
    card.append(make("h2", "Đồng hạng"), make("p", "Chưa phân biệt được nhóm đứng đầu.", "desc"));
  } else if (result?.label) {
    card.append(make("h2", result.label), make("p", labels[result.label], "desc"));
  } else {
    card.append(make("h2", "Chưa định tuyến", "muted"), make("p", "Chưa có nhóm đứng đầu duy nhất.", "desc"));
  }
  if (result) {
    if (result.top) {
      card.append(make("p", "Ba mã dẫn đầu · " + result.top.join(" · "), "rank"));
    }
    const meter = make("div", undefined, "meter");
    meter.append(make("p", format(result.count) + " SNP đã sử dụng"));
    card.append(meter);
  }
  return card;
}

function interpret(result) {
  const { group, direct, routed } = result;
  if (result.mode === "empty") {
    if (result.selectedPanelSize) return ["Chưa có kiểu gen khớp panel", "Thử lại với tệp của mẫu có kiểu gen hợp lệ tại các vị trí đã chọn."];
    if (panel) {
      return ["Đã nhận panel · " + format(panel.ids.size) + " vị trí khớp",
        "Chưa có kiểu gen hợp lệ của mẫu. Chọn VCF hoặc bảng SNP để lấy kiểu gen tại các vị trí này. Bạn cũng có thể tải bảng trống theo panel, điền Dosage rồi chọn lại tệp."];
    }
    return ["Chưa có kiểu gen phù hợp",
      "Kiểm tra tọa độ GRCh38, REF, ALT và kiểu gen của mẫu." +
      (result.selectedPanelSize ? " VCF cần có vị trí khớp với panel bạn vừa chọn." :
        localData ? " Các vị trí cần có dữ liệu đối chiếu trong tập huấn luyện." :
        " Bản tĩnh chỉ hỗ trợ 6.722 SNP có sẵn. Mở máy chủ BGA để tra thêm vị trí.")];
  }
  if (result.mode === "flexible") {
    const title = "Xếp hạng tham khảo · " + format(result.stats.matched) + " SNP";
    if (direct.tied || group.tied || routed?.tied) return [title, "Có các nhóm đồng hạng. Chưa xác định được một kết quả duy nhất."];
    if (direct.label !== routed.label) return [title,
      "Nhóm dẫn đầu là " + regions[group.label] + ". Phân loại trực tiếp chọn " + populations[direct.label] +
      " (" + direct.label + "), còn phân cấp chọn " + populations[routed.label] + " (" + routed.label + ")."];
    return [title, "Nhóm dẫn đầu là " + regions[group.label] + " (" + group.label +
      "). Cả hai cách xếp hạng đều chọn " + populations[direct.label] + " (" + direct.label + ")."];
  }
  if (direct.label === routed.label) {
    return ["Quần thể tham chiếu gần nhất · " + direct.label,
      "Cả hai cách phân loại đều chọn " + populations[direct.label] + " (nhóm " + regions[group.label] + ")."];
  }
  return ["Hai cách phân loại cho kết quả khác nhau",
    "Mô hình trực tiếp chọn " + direct.label + ", còn mô hình phân cấp chọn " + routed.label + ". Chưa có kết quả thống nhất ở cấp quần thể."];
}

function showResults(result, demo, files, selected) {
  const {stats, group, direct, routed} = result;
  const [title, explanation] = interpret(result);
  const notice = result.confirmed ? "Tệp có thông tin hệ gen phù hợp với GRCh38." :
    "Tệp thiếu thông tin xác nhận hệ gen. Kết quả giả định tọa độ GRCh38 (hg38).";
  const source = files.length === 1 ? files[0].name : files.length + " tệp";
  byId("run-info").textContent = (demo ? "Mẫu minh họa" : source) +
    (selected ? " · Mẫu " + selected : "") + " · GRCh38";
  byId("demo-label").hidden = !demo;
  byId("summary").textContent = title;
  byId("explanation").textContent = explanation;
  byId("caution").hidden = result.mode !== "flexible";
  byId("panel-actions").hidden = !panel;
  byId("cards").hidden = result.mode === "empty";
  byId("cards").replaceChildren(
    resultCard("Nhóm tham chiếu", "globe", "", group, regions),
    resultCard("Phân loại trực tiếp", "people", "blue", direct, populations),
    resultCard("Phân loại phân cấp", "dna", "green", routed, populations)
  );
  const values = [
    ["Dòng đã đọc", stats.rows],
    ["SNP hợp lệ", stats.matched],
    ["Sai allele", stats.allele],
    ["Thiếu GT hoặc bị lọc", stats.missing + stats.filter]
  ];
  byId("statistics").replaceChildren(...values.map(([name, value]) => {
    const entry = make("div");
    entry.append(make("span", name), make("strong", format(value)));
    return entry;
  }));
  byId("build-note").textContent = notice;
  byId("coverage-note").textContent =
    (result.selectedPanelSize ? "Giới hạn theo panel đã chọn gồm " + format(result.selectedPanelSize) + " SNP. " : "") +
    (result.extraUsed ? "Có " + format(result.extraUsed) + " SNP được tra thêm từ dữ liệu huấn luyện trên máy. " : "") +
    (result.wholeGenome ? "VCF lớn được phân tích trên các vị trí có sẵn. Để dùng vị trí khác, hãy chọn danh sách panel trước. " : "") +
    (stats.duplicates ? "Đã gộp " + format(stats.duplicates) + " dòng trùng khớp. " : "") +
    (result.mode === "flexible" ? "Cả ba cách tính dùng chung các SNP khớp trong tệp. " : "") +
    "SNP thiếu kiểu gen được bỏ qua.";
  byId("welcome").hidden = true;
  byId("results").hidden = false;
  const describe = prediction => prediction && {
    ...prediction, reference: regions[prediction.label] || populations[prediction.label] || null
  };
  report = {
    ...result, simulated: demo, summary: title, interpretation: explanation,
    group: describe(group), direct: describe(direct), routed: describe(routed),
    referenceBuild: notice, caution: result.mode === "flexible" ? byId("caution").textContent : null,
    scope: byId("results").querySelector(".interpret").firstChild.textContent.trim()
  };
  if (!byId("phan-tich").hidden) {
    window.scrollTo(0, 0);
    byId("result-title").focus({ preventScroll: true });
  }
}

async function run(files, demo = false, scope = null) {
  if (!files.length || controller) return;
  controller = new AbortController();
  panel = null;
  if (!scope) report = null;
  byId("results").hidden = true;
  byId("welcome").hidden = false;
  window.scrollTo(0, 0);
  let selected = "";
  byId("error-text").textContent = "";
  byId("progress").value = 0;
  byId("progress-text").textContent = "Đang kiểm tra định dạng và hệ gen…";
  state("reading");
  try {
    const result = await BGA.analyze(files, {
      signal: controller.signal, scope,
      resolveSites: localData ? resolveSites : null,
      onPanel(value) { panel = value; },
      async chooseSample(ids) {
        selected = await chooseSample(ids);
        return selected;
      },
      onProgress(ratio, stats) {
        byId("progress").value = ratio;
        byId("progress-text").textContent = Math.floor(100 * ratio) + "% · " + format(stats.matched) + " SNP khớp";
      }
    });
    if (scope && !result.stats.matched) panel = scope;
    showResults(result, demo, files, selected);
    state("waiting");
  } catch (error) {
    if (scope) panel = scope;
    if (scope && error.name === "AbortError") {
      byId("results").hidden = false;
      byId("welcome").hidden = true;
      state("waiting");
    } else if (error.name === "AbortError") state("waiting");
    else {
      byId("error-text").textContent = error.message;
      state("failure");
    }
  } finally {
    controller = null;
    byId("progress-text").textContent = "";
  }
}

byId("export").addEventListener("click", () => {
  if (report) download(new Blob([JSON.stringify(report, null, 2)], {type: "application/json"}), "BGA-Atlas.json");
});
const sampleFile = byId("sample-file");
byId("add-sample").addEventListener("click", () => sampleFile.click());
byId("save-panel").addEventListener("click", () => {
  if (panel) download(BGA.panelTemplate(panel.ids), "panel_GRCh38.csv");
});
sampleFile.addEventListener("change", () => {
  const files = Array.from(sampleFile.files);
  sampleFile.value = "";
  if (files.length && panel) run(files, false, panel);
});
byId("reset").addEventListener("click", () => {
  panel = null;
  report = null;
  for (const id of ["cards","statistics","run-info","summary","explanation","build-note","coverage-note"]) {
    byId(id).replaceChildren();
  }
  byId("results").hidden = true;
  byId("welcome").hidden = false;
  window.scrollTo(0, 0);
  byId("choose").focus({ preventScroll: true });
});
byId("cancel").addEventListener("click", () => controller?.abort());
byId("back").addEventListener("click", () => {
  panel = null;
  state("waiting");
});
byId("demo").addEventListener("click", () => run([BGA.example("vcf")], true));
const input = byId("file");
const drop = byId("drop");
byId("choose").addEventListener("click", () => input.click());
byId("retry").addEventListener("click", () => (panel ? sampleFile : input).click());
input.addEventListener("change", () => {
  const files = Array.from(input.files);
  input.value = "";
  run(files);
});
drop.addEventListener("click", event => {
  if (!event.target.closest("button,input") && !byId("waiting").hidden) input.click();
});
for (const name of ["dragover","drop"]) {
  window.addEventListener(name, event => {
    if (event.dataTransfer.types.includes("Files")) event.preventDefault();
  });
}
drop.addEventListener("dragover", event => {
  if (!controller && event.dataTransfer.types.includes("Files")) {
    event.preventDefault();
    drop.classList.add("dragging");
  }
});
drop.addEventListener("dragleave", event => {
  if (!drop.contains(event.relatedTarget)) drop.classList.remove("dragging");
});
drop.addEventListener("drop", event => {
  event.preventDefault();
  drop.classList.remove("dragging");
  run(Array.from(event.dataTransfer.files));
});
