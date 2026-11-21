import markdown
import os
import subprocess

md_path = 'output/lab2_report.md'
html_path = 'output/lab2_report.html'
pdf_path = os.path.abspath('output/lab2_report.pdf')

with open(md_path, 'r', encoding='utf-8') as f:
    text = f.read()

# Convert markdown to html
html_body = markdown.markdown(text, extensions=['extra', 'tables'])

# Full standalone HTML with clean, modern CSS for printing/PDF
html_content = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>CV Lab 2 Report</title>
<style>
  @page {
    margin: 15mm 15mm 15mm 15mm;
    size: A4;
  }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.5;
    color: #24292e;
    max-width: 900px;
    margin: 0 auto;
    padding: 20px;
  }
  h1, h2, h3, h4 {
    color: #1a1e24;
    border-bottom: 1px solid #eaecef;
    padding-bottom: 0.3em;
    margin-top: 24px;
    margin-bottom: 16px;
  }
  h1 { font-size: 2em; text-align: center; border: none; }
  h2 { font-size: 1.4em; }
  h3 { font-size: 1.15em; border: none; }
  code {
    background-color: #f6f8fa;
    border-radius: 3px;
    font-family: SFMono-Regular, Consolas, 'Liberation Mono', Menlo, monospace;
    font-size: 88%;
    padding: 0.2em 0.4em;
  }
  pre code {
    display: block;
    padding: 10px;
    overflow-x: auto;
  }
  img {
    max-width: 85%;
    height: auto;
    display: block;
    margin: 12px auto;
    border-radius: 4px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.12);
  }
  table {
    border-collapse: collapse;
    width: 100%;
    margin: 15px 0;
  }
  th, td {
    border: 1px solid #dfe2e5;
    padding: 6px 13px;
  }
  tr:nth-child(2n) {
    background-color: #f6f8fa;
  }
  hr {
    height: 0.2em;
    padding: 0;
    margin: 20px 0;
    background-color: #e1e4e8;
    border: 0;
  }
</style>
</head>
<body>
""" + html_body + """
</body>
</html>"""

with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html_content)

print('Generated HTML at:', html_path)

edge_exe = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
if os.path.exists(edge_exe):
    file_uri = os.path.abspath(html_path)
    cmd = [
        edge_exe,
        '--headless',
        '--disable-gpu',
        '--no-pdf-header-footer',
        f'--print-to-pdf={pdf_path}',
        file_uri
    ]
    subprocess.run(cmd, check=True)
    if os.path.exists(pdf_path):
        print(f'Successfully generated PDF: {pdf_path} ({os.path.getsize(pdf_path)} bytes)')
