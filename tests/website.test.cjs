const test = require("node:test");
const assert = require("node:assert/strict");
const { gzipSync } = require("node:zlib");

globalThis.fflate = require("../website/assets/fflate.js");
require("../website/model.js");
require("../website/analysis.js");

function analyze(files, chooseSample = () => assert.fail("Unexpected sample prompt")) {
  return BGA.analyze(files, { signal: new AbortController().signal, chooseSample, onProgress() {} });
}

const [first, second] = BGA_MODEL.variants;
const [chrom, pos, ref, alt] = first.split(":");
const header = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tHG000000";
const row = [chrom, pos, ".", ref, alt, ".", "PASS", ".", "GT", "0/1"].join("\t");

test("Mẫu mô phỏng cho cùng kết quả từ CSV, VCF và VCF nén", async () => {
  const vcf = BGA.example("vcf");
  const gz = new File([gzipSync(await vcf.text())], "demo.vcf.gz");
  for (const file of [BGA.example("csv"), vcf, gz]) {
    const result = await analyze([file]);
    assert.equal(result.stats.matched, 6722);
    assert.deepEqual(result.group, { label: "EAS", count: 1000 });
    assert.deepEqual(result.direct, { label: "KHV", count: 1000 });
    assert.deepEqual(result.routed, { label: "KHV", count: 1000 });
  }
});

test("Mã mẫu bắt đầu bằng HG được đọc đúng, chỉ lấy mẫu đã chọn", async () => {
  const contents = header + "\tB\n" + row + "\t./.\n";
  const file = new File([contents], "multi.vcf");
  const result = await analyze([file], ids => ids[0]);
  assert.equal(result.stats.matched, 1);
  assert.equal(result.confirmed, false);
  const missing = await analyze([file], ids => ids[1]);
  assert.equal(missing.stats.missing, 1);
  assert.equal(missing.stats.matched, 0);
  assert.equal(missing.group.label, null);
});

test("Loại bỏ bản ghi sai allele, không đạt bộ lọc hoặc thiếu GT", async () => {
  const swapped = [chrom, pos, ".", alt, ref, ".", "PASS", ".", "GT", "0/0"].join("\t");
  const data = [header, swapped, row.replace("PASS", "LowQual"), row.replace("0/1", "./.")].join("\n");
  const { stats } = await analyze([new File([data], "invalid.vcf")]);
  assert.deepEqual(stats, { rows: 3, matched: 0, allele: 1, filter: 1, missing: 1, duplicates: 0 });
});

test("Giữ ô trống ở cuối dòng TSV, gộp trùng và chặn kiểu gen mâu thuẫn", async () => {
  const data = ["VariantID\tDosage", first + "\t", second + "\t1", second + "\t1"].join("\n");
  const { stats } = await analyze([new File([data], "table.tsv")]);
  assert.equal(stats.missing, 1);
  assert.equal(stats.matched, 1);
  assert.equal(stats.duplicates, 1);
  await assert.rejects(analyze([new File([data + "\n" + second + "\t2"], "table.tsv")]), /khác nhau/);
});

test("Từ chối sai hệ gen và không trộn các VCF khác mẫu", async () => {
  const file = new File([header + "\n" + row], "a.vcf");
  for (const reference of ["##reference=GRCh37", "##reference=hg19.fa", "##contig=<ID=1,length=249250621>"]) {
    await assert.rejects(analyze([new File([reference + "\n", file], "other.vcf")]), /GRCh38/);
  }
  const other = new File([header.replace("HG000000", "B") + "\n" + row], "b.vcf");
  await assert.rejects(analyze([file, other]), /mẫu đã chọn/);
});

test("Panel nhỏ tự chọn dùng chung đúng các kiểu gen hợp lệ ở mọi tầng", async () => {
  for (const n of [1, 17, 61, 245, 799, 800, 999]) {
    const calls = new Int8Array(BGA.panelSize).fill(-1);
    for (let i = 0; i < n; i++) calls[i] = i % 3;
    const result = BGA.classify(calls);
    assert.equal(result.mode, "flexible");
    for (const item of [result.group, result.direct, result.routed]) {
      assert.equal(item.count, n);
      assert.ok(item.label);
      assert.equal(item.top.length, 3);
    }
  }
  const example = await analyze([BGA.example("small")]);
  assert.equal(example.stats.matched, 60);
  assert.equal(example.mode, "flexible");
});

test("Chọn danh sách trước rồi đọc riêng kiểu gen thuộc panel đó", async () => {
  const options = { signal: new AbortController().signal, onProgress() {} };
  let scope;
  const csv = new File([["VariantID", first, second, first].join("\n")], "panel.csv");
  const panel = await BGA.analyze([csv], { ...options, onPanel(p) { scope = p; } });
  assert.equal(panel.mode, "empty");
  assert.equal(panel.direct.label, null);
  assert.equal(scope.ids.size, 2);
  assert.equal((await BGA.panelTemplate(scope.ids).text()).trim().split("\n").length, 3);
  const sample = await BGA.analyze([BGA.example("vcf")], { ...options, scope });
  assert.equal(sample.group.count, 2);
  assert.equal(sample.selectedPanelSize, 2);
  assert.equal(sample.stats.matched, 2);
  assert.equal(sample.mode, "flexible");
});

test("Tọa độ ngoài mô hình dùng thống kê do máy chủ cục bộ trả về", async () => {
  const table = "CHROM,POS,REF,ALT,Dosage\n1,10583,G,A,1\n1,13649,G,C,2\n";
  const input = new File([table], "new.csv");
  const offline = await analyze([input]);
  assert.equal(offline.mode, "empty");
  const result = await BGA.analyze([input], {
    signal: new AbortController().signal, onProgress() {},
    async resolveSites(coords) {
      assert.deepEqual(coords, [[1,10583], [1,13649]]);
      const raw = Buffer.alloc(78, 20).toString("base64");
      return { "1:10583:G:A": raw, "1:13649:G:T": raw };
    }
  });
  assert.equal(result.extraUsed, 1);
  assert.equal(result.stats.allele, 1);
  assert.equal(result.stats.matched, 1);
  assert.equal(result.mode, "flexible");
});

test("Không sử dụng tiên nghiệm để gán nhãn khi không có kiểu gen", async () => {
  const calls = new Int8Array(BGA.panelSize).fill(-1);
  assert.equal(BGA.classify(calls).mode, "empty");
  const blank = await analyze([BGA.example("blank")]);
  assert.equal(blank.group.label, null);
  assert.equal(blank.direct.label, null);
  assert.equal(blank.routed, null);
});
