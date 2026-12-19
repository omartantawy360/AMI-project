import re
import subprocess
from pathlib import Path

def generate_pdf():
    md_path = Path("AMI_DETECTION_EXPERIMENT_REPORT.md")
    with open(md_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    html_body = []
    in_table = False
    in_pre = False

    for line in lines:
        line_str = line.strip()
        if line_str.startswith("```"):
            if in_pre:
                html_body.append("</pre>")
                in_pre = False
            else:
                html_body.append("<pre>")
                in_pre = True
            continue
        if in_pre:
            html_body.append(line.rstrip())
            continue

        if line_str.startswith("|") and line_str.endswith("|"):
            if "---" in line_str:
                continue
            cells = [c.strip() for c in line_str.strip("|").split("|")]
            if not in_table:
                in_table = True
                html_body.append("<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in cells) + "</tr></thead><tbody>")
            else:
                html_body.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
            continue
        else:
            if in_table:
                html_body.append("</tbody></table>")
                in_table = False

        if line_str.startswith("# "):
            html_body.append(f"<h1>{line_str[2:]}</h1>")
        elif line_str.startswith("## "):
            html_body.append(f"<h2>{line_str[3:]}</h2>")
        elif line_str.startswith("### "):
            html_body.append(f"<h3>{line_str[4:]}</h3>")
        elif line_str.startswith("> "):
            html_body.append(f"<blockquote>{line_str[2:]}</blockquote>")
        elif line_str.startswith("* ") or line_str.startswith("- "):
            html_body.append(f"<li>{line_str[2:]}</li>")
        elif line_str == "---":
            html_body.append("<hr>")
        elif line_str:
            html_body.append(f"<p>{line_str}</p>")

    if in_table:
        html_body.append("</tbody></table>")

    body_content = "\n".join(html_body)
    body_content = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", body_content)
    body_content = re.sub(r"`(.*?)`", r"<code>\1</code>", body_content)

    full_html = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<title>AMI Detection Report</title>
<style>
  @page {{ size: A4; margin: 15mm; }}
  body {{ font-family: 'Segoe UI', Tahoma, Arial, sans-serif; line-height: 1.6; color: #1a202c; direction: rtl; }}
  h1 {{ color: #1a365d; font-size: 20px; border-bottom: 2px solid #3182ce; padding-bottom: 6px; margin-top: 0; }}
  h2 {{ color: #2b6cb0; font-size: 16px; margin-top: 20px; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; }}
  h3 {{ color: #2d3748; font-size: 14px; margin-top: 12px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 11px; direction: ltr; }}
  th, td {{ border: 1px solid #cbd5e0; padding: 6px 8px; text-align: center; }}
  th {{ background-color: #ebf8ff; color: #2b6cb0; font-weight: bold; }}
  tr:nth-child(even) {{ background-color: #f7fafc; }}
  code {{ background-color: #edf2f7; padding: 2px 4px; border-radius: 3px; font-family: Consolas, monospace; direction: ltr; display: inline-block; font-size: 11px; }}
  pre {{ background-color: #edf2f7; padding: 10px; border-radius: 4px; font-family: Consolas, monospace; direction: ltr; text-align: left; font-size: 10px; }}
  blockquote {{ border-right: 4px solid #3182ce; padding: 6px 12px; margin: 12px 0; background: #ebf8ff; color: #2c5282; border-radius: 0 4px 4px 0; }}
  li {{ margin-bottom: 3px; font-size: 13px; }}
  p {{ margin: 6px 0; font-size: 13px; }}
  hr {{ border: 0; border-top: 1px solid #e2e8f0; margin: 15px 0; }}
</style>
</head>
<body>
{body_content}
</body>
</html>"""

    html_path = Path("report_temp.html").resolve()
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(full_html)

    edge_exe = "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe"
    pdf_out = Path("AMI_DETECTION_EXPERIMENT_REPORT.pdf").resolve()

    cmd = [edge_exe, "--headless", "--disable-gpu", f"--print-to-pdf={pdf_out}", html_path.as_uri()]
    subprocess.run(cmd, check=True)
    if html_path.exists():
        html_path.unlink()
    print("PDF generated successfully at:", pdf_out)

if __name__ == "__main__":
    generate_pdf()
