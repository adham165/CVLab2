"""
Report Converter: Markdown -> HTML (with KaTeX & MathJax) -> High-Quality PDF
Guarantees:
1. Zero math mangling: LaTeX formulas are protected from Markdown parser underscores.
2. Full mathematical typography: Rendered with KaTeX / MathJax.
3. High-quality vector printing: Generates print-ready A4 PDF via headless Edge.
"""

import os
import re
import subprocess
import markdown

md_path = 'output/lab2_report.md'
html_path = 'output/lab2_report.html'
pdf_path = os.path.abspath('output/lab2_report.pdf')

with open(md_path, 'r', encoding='utf-8') as f:
    text = f.read()

math_map = {}

# Protect display math $$ ... $$
def repl_display(m):
    key = f"%%MATH_DISP_{len(math_map)}%%"
    math_map[key] = f'<div class="math-display">$${m.group(1).strip()}$$</div>'
    return key

# Protect inline math $ ... $
def repl_inline(m):
    key = f"%%MATH_INL_{len(math_map)}%%"
    math_map[key] = f'<span class="math-inline">${m.group(1).strip()}$</span>'
    return key

# 1. Protect all LaTeX math expressions
text = re.sub(r'\$\$(.+?)\$\$', repl_display, text, flags=re.DOTALL)
text = re.sub(r'(?<!\\)\$([^\$\n]+?)(?<!\\)\$', repl_inline, text)

# 2. Convert markdown to HTML
html_body = markdown.markdown(text, extensions=['extra', 'tables', 'fenced_code', 'nl2br'])

# 3. Restore all protected math expressions
for key, val in math_map.items():
    html_body = html_body.replace(key, val)

# Full standalone HTML with KaTeX and professional print styling
html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CV Lab 2: Augmented Reality & Image Mosaics Report</title>

<!-- KaTeX Styles & Scripts -->
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/contrib/auto-render.min.js"></script>

<style>
  @page {{
    margin: 15mm 15mm 15mm 15mm;
    size: A4;
  }}
  @media print {{
    body {{
      max-width: 100% !important;
      padding: 0 !important;
      font-size: 10.5pt;
    }}
    h1, h2, h3, h4 {{
      page-break-after: avoid;
    }}
    img {{
      max-height: 420px !important;
      page-break-inside: avoid;
    }}
    table, pre, blockquote, .math-display {{
      page-break-inside: avoid;
    }}
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.6;
    color: #24292e;
    max-width: 920px;
    margin: 0 auto;
    padding: 30px 20px;
    background-color: #ffffff;
  }}
  h1 {{
    font-size: 2.1em;
    font-weight: 700;
    text-align: center;
    color: #1a1e24;
    margin-bottom: 4px;
    border: none;
  }}
  h2 {{
    font-size: 1.5em;
    font-weight: 600;
    color: #1a1e24;
    border-bottom: 2px solid #eaecef;
    padding-bottom: 0.3em;
    margin-top: 32px;
    margin-bottom: 16px;
  }}
  h3 {{
    font-size: 1.25em;
    font-weight: 600;
    color: #2b3137;
    margin-top: 24px;
    margin-bottom: 12px;
  }}
  h4 {{
    font-size: 1.05em;
    font-weight: 600;
    color: #3f444e;
    margin-top: 18px;
    margin-bottom: 8px;
  }}
  p {{
    margin-top: 0;
    margin-bottom: 14px;
    text-align: justify;
  }}
  ul, ol {{
    margin-top: 0;
    margin-bottom: 16px;
    padding-left: 24px;
  }}
  li {{
    margin-bottom: 6px;
  }}
  code {{
    background-color: #f6f8fa;
    border-radius: 4px;
    font-family: SFMono-Regular, Consolas, 'Liberation Mono', Menlo, monospace;
    font-size: 88%;
    padding: 0.2em 0.45em;
    color: #d73a49;
  }}
  pre {{
    background-color: #f6f8fa;
    border-radius: 6px;
    padding: 14px;
    overflow-x: auto;
    border: 1px solid #e1e4e8;
    margin-bottom: 18px;
  }}
  pre code {{
    background-color: transparent;
    padding: 0;
    color: #24292e;
  }}
  img {{
    max-width: 90%;
    max-height: 480px;
    object-fit: contain;
    display: block;
    margin: 18px auto 8px auto;
    border-radius: 6px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.12);
  }}
  em {{
    color: #586069;
  }}
  table {{
    border-collapse: collapse;
    width: 100%;
    margin: 20px 0;
    font-size: 0.95em;
  }}
  th, td {{
    border: 1px solid #dfe2e5;
    padding: 8px 14px;
    text-align: left;
  }}
  th {{
    background-color: #f6f8fa;
    font-weight: 600;
  }}
  tr:nth-child(2n) {{
    background-color: #fafbfc;
  }}
  hr {{
    height: 0.15em;
    margin: 28px 0;
    background-color: #e1e4e8;
    border: 0;
  }}
  .math-display {{
    text-align: center;
    margin: 16px 0;
    overflow-x: auto;
  }}
  .katex {{
    font-size: 1.08em;
  }}
  .katex-display {{
    margin: 14px 0 !important;
  }}
</style>
</head>
<body>

{html_body}

<script>
  document.addEventListener("DOMContentLoaded", function() {{
    renderMathInElement(document.body, {{
      delimiters: [
        {{left: "$$", right: "$$", display: true}},
        {{left: "$", right: "$", display: false}}
      ],
      throwOnError: false
    }});
  }});
</script>
</body>
</html>
"""

with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html_content)

print(f"Generated clean HTML with KaTeX at: {html_path}")

# Generate PDF via Microsoft Edge Headless with virtual-time-budget for KaTeX rendering
edge_exe = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
if os.path.exists(edge_exe):
    file_uri = os.path.abspath(html_path)
    cmd = [
        edge_exe,
        '--headless',
        '--disable-gpu',
        '--no-pdf-header-footer',
        '--virtual-time-budget=6000',
        f'--print-to-pdf={pdf_path}',
        file_uri
    ]
    subprocess.run(cmd, check=True)
    if os.path.exists(pdf_path):
        size_mb = os.path.getsize(pdf_path) / (1024 * 1024)
        print(f"Successfully generated PDF: {pdf_path} ({size_mb:.2f} MB)")
