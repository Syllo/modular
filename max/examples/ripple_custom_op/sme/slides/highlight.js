// Minimal syntax highlighter for the slides' code blocks: <pre class="lang-X">
// with X in mojo, python, sh. Colors live in index.html (.hl-* classes).

const KEYWORDS = {
  mojo: "def fn struct trait var let alias comptime raises return if elif else for in while " +
        "from import as with try except raise pass break continue and or not is " +
        "True False None self mut out owned ref read deinit",
  python: "def class return if elif else for in while from import as with try except " +
          "raise pass break continue and or not is lambda yield True False None self",
  sh: "",
  asm: "",
  cpp: "if else for while return const auto void bool int size_t int8_t int32_t uint32_t float " +
       "extern struct namespace template typename static_cast reinterpret_cast constexpr " +
       "__arm_new __arm_locally_streaming",
};

const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function tokenize(src, lang) {
  const kw = new Set(KEYWORDS[lang].split(" ").filter(Boolean));
  const rules = lang === "sh" ? [
    ["comment", /#[^\n]*/y],
    ["string", /"(?:[^"\\]|\\.)*"|'[^']*'/y],
    ["var", /\$\w+|\$\{[^}]*\}/y],
    ["kw", /\b[A-Z_][A-Z0-9_]*(?==)/y],
    ["plain", /[^#"'$A-Z]+|./y],
  ] : lang === "asm" ? [
    ["comment", /\/\/[^\n]*/y],
    ["kw", /\b(?:smopa|addha|zero|smstart|smstop|mova)\b/y],
    ["fn", /\b(?:ld1b|ldr|st1b|scvtf|fmad|frintn|fcvtzs|sclamp|uzp1|splice|mov|add|cmp|b\.lo|b\.ne)\b/y],
    ["type", /\bza\d?(?:h\.b)?(?:\.s)?\b|\{za\}/y],
    ["number", /#?0x[0-9a-f]+|#\d+/y],
    ["plain", /[^/a-z#{]+|./y],
  ] : lang === "cpp" ? [
    ["comment", /\/\/[^\n]*/y],
    ["deco", /#\w+/y],
    ["string", /"(?:[^"\\\n]|\\.)*"/y],
    ["number", /\b\d[\d_]*(?:\.\d+)?\b/y],
    ["word", /[A-Za-z_]\w*/y],
    ["plain", /[^#"\/\w]+|./y],
  ] : [
    ["comment", /#[^\n]*/y],
    ["string", /"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'/y],
    ["deco", /@[\w.]+/y],
    ["number", /\b\d[\d_]*(?:\.\d+)?\b/y],
    ["word", /[A-Za-z_]\w*/y],
    ["plain", /[^#"'@\w]+|./y],
  ];
  let out = "", i = 0, prev = "";
  while (i < src.length) {
    for (const [kind, re] of rules) {
      re.lastIndex = i;
      const m = re.exec(src);
      if (!m) continue;
      const t = m[0];
      let cls = kind;
      if (kind === "word") {
        cls = kw.has(t) ? "kw"
          : (prev === "def" || prev === "fn" || prev === "struct" || prev === "class") ? "fn"
          : /^[A-Z]/.test(t) ? "type"
          : src[i + t.length] === "(" || src[i + t.length] === "[" ? "call" : "plain";
        prev = t;
      }
      out += cls === "plain" ? esc(t) : `<span class="hl-${cls}">${esc(t)}</span>`;
      i += t.length;
      break;
    }
  }
  return out;
}

for (const pre of document.querySelectorAll("pre[class*='lang-']")) {
  const lang = [...pre.classList].find((c) => c.startsWith("lang-")).slice(5);
  if (!(lang in KEYWORDS)) continue;
  let html = tokenize(pre.textContent, lang);
  // data-mark="a-b": emphasize lines a..b (1-based); tokens never span lines.
  const mark = pre.dataset.mark?.match(/^(\d+)(?:-(\d+))?$/);
  if (mark) {
    const from = +mark[1], to = +(mark[2] ?? mark[1]);
    html = html.split("\n").map((line, i) =>
      i + 1 >= from && i + 1 <= to ? `<span class="hl-mark">${line}</span>` : line).join("\n");
  }
  pre.innerHTML = html;
}
