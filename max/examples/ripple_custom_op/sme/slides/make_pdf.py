# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Renders the slide deck to a PDF, one 16:9 page per slide, light theme.

Usage: make_pdf.py <url> <out.pdf>
Print layout is injected at render time; index.html is not changed.
"""

import sys

from playwright.sync_api import sync_playwright

url, out = sys.argv[1], sys.argv[2]
CSS = """
@page { size: 1408px 792px; margin: 0; }
html, body { height: auto !important; }
.slide { display: block !important; position: relative !important; inset: auto !important;
  width: 1408px; height: 792px; overflow: hidden !important; break-after: page; }
.slide:last-of-type { break-after: auto; }
.footer { display: none !important; }
.pdf-num { position: absolute; right: 32px; bottom: 18px; font-size: 14px; color: var(--text-secondary); }
details { display: none !important; }
"""
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(
        viewport={"width": 1408, "height": 792}, color_scheme="light"
    )
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(url)
    pg.wait_for_timeout(1500)
    pg.add_style_tag(content=CSS)
    pg.evaluate("""() => {
      const s = [...document.querySelectorAll('.slide')];
      s.forEach((el, i) => { const n = document.createElement('span');
        n.className = 'pdf-num'; n.textContent = `${i + 1} / ${s.length}`; el.appendChild(n); });
    }""")
    # The keyboard hint on the title slide means nothing on paper.
    pg.evaluate("""() => { for (const p of document.querySelectorAll('.slide p'))
      if (p.textContent.includes('to navigate')) p.remove(); }""")
    # Shrink only what overflows: code blocks, and the idea slide's box row.
    report = pg.evaluate("""() => {
      const fit = (el, box) => { let f = parseFloat(getComputedStyle(el).fontSize);
        while (box(el) && f > 9) { f -= 0.5; el.style.fontSize = f + 'px'; } return f; };
      const out = [];
      for (const pre of document.querySelectorAll('pre'))
        fit(pre, (e) => e.scrollWidth > e.clientWidth + 1);
      document.querySelectorAll('.stack').forEach((e) => { e.style.flexWrap = 'nowrap'; });
      for (const st of document.querySelectorAll('.slide > .stack')) {
        fit(st, (e) => e.scrollWidth > e.clientWidth + 1);
      }
      document.querySelectorAll('.slide').forEach((sl, i) => {
        if (sl.scrollHeight > sl.clientHeight + 1) out.push(`slide ${i + 1} too tall by ${sl.scrollHeight - sl.clientHeight}px`);
      });
      return out;
    }""")
    print("overflow:", report)
    pg.emulate_media(media="screen")
    pg.wait_for_timeout(500)
    pg.pdf(
        path=out,
        width="1408px",
        height="792px",
        print_background=True,
        margin={"top": "0", "bottom": "0", "left": "0", "right": "0"},
    )
    print("errors:", errs[:5])
    b.close()
