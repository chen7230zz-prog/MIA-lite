"""In-app help dialog: usage instructions and contact information."""
from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

CONTACT_EMAIL = "chen7230zz@gmail.com"

HELP_HTML = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
  body {{ font-family: "Microsoft YaHei UI", "Microsoft YaHei", sans-serif; font-size: 13px;
          color: #1e1e1e; line-height: 1.65; margin: 0; }}
  h1 {{ font-size: 20px; margin: 2px 0 8px 0; color: #163b5c; }}
  h2 {{ font-size: 15px; margin: 16px 0 5px 0; color: #1f4e79;
        border-bottom: 1px solid #c9d6e2; padding-bottom: 2px; }}
  p {{ margin: 5px 0; }}
  ul, ol {{ margin: 5px 0 5px 20px; padding: 0; }}
  li {{ margin: 3px 0; }}
  code {{ font-family: Consolas, monospace; background: #eef2f6; padding: 0 4px; }}
  .note {{ background: #f2f6fa; border-left: 3px solid #1f5f9e; padding: 7px 10px; margin: 8px 0; }}
  .contact {{ font-size: 15px; font-weight: 600; }}
  a {{ color: #1f5f9e; text-decoration: none; }}
  table {{ border-collapse: collapse; margin: 6px 0; }}
  td {{ padding: 2px 18px 2px 0; vertical-align: top; }}
  td.key {{ font-family: Consolas, monospace; color: #1f4e79; white-space: nowrap; }}
</style>
</head>
<body>
<h1>MemAudit-Lite 使用方法</h1>
<p>MemAudit-Lite 是面向对话记忆筛选过程的本地离线审计工具。程序不启动网络服务，不调用在线模型，不读取聊天内容或账号凭据；所有审计均在当前进程中完成。</p>

<h2>一、单题实时审计</h2>
<ol>
  <li>打开“审计”页，在左侧按 <code>query_id</code>、问题关键词或数据集筛选查询。</li>
  <li>调整方法、预算 <code>B</code>、条数 <code>K</code>、<code>α</code> 或半衰期 <code>H</code>，当前查询会立即重新计算，无需点击“运行”。</li>
  <li>点击“暂停实时重算”可冻结自动刷新；暂停期间更改参数或切换查询会被挂起，点击“继续实时重算”后一次性应用。</li>
  <li>点击候选行查看逐条评分构成、Token、累计 Token、匹配关键词、时间年龄、淘汰原因与 DP 参照；可导出 Markdown/HTML 报告。</li>
  <li>通过“文件 → 打开审计输入”可载入自定义的 <code>dialog.json</code> 与 <code>memory.json</code>。</li>
</ol>

<h2>二、批量实时审计（可暂停）</h2>
<ol>
  <li>打开“实时审计”页，选择范围（全部基准、快速预览或单个数据集）、方法、<code>B</code>/<code>K</code>/<code>α</code>/<code>H</code> 与节流间隔。</li>
  <li>点击“开始实时审计”。每完成一题，结果表、汇总指标、累计指标曲线与逐题耗时曲线立即更新，无须等待整批结束。</li>
  <li>点击“暂停”可在任意时刻冻结队列；当前题完成后停止取下一题，进度、指标与已完成结果保持不变。</li>
  <li>点击“继续”从断点恢复；点击“停止”结束本批次，已完成结果保留；点击“清空”重置当前批次。</li>
  <li>双击结果行或点击“查看所选”可跳转到审计页查看该题完整候选；点击“导出 CSV”保存逐题指标。</li>
</ol>
<div class="note">说明：批处理采用合作式暂停，暂停指令立即生效，正在执行的单题会先完成再冻结，以保证断点一致、结果可复现。</div>

<h2>三、其他页签</h2>
<ul>
  <li><b>方法比较</b>：七种方法的主表、预算敏感性曲线、分数据集结果与配对检验。</li>
  <li><b>参数与成本</b>：<code>α×H</code> 消融、单因素对照、关键词变体、CPU 成本与成本—精度散点。</li>
  <li><b>数据与标注</b>：数据集构成、候选池规模、银标准标签分布与查询浏览器。</li>
  <li><b>文档与结果</b>：文档清单、README、文件说明与复现状态。</li>
  <li><b>AI 联动</b>：识别当前桌面 AI 客户端与本地模型服务，并用中文指令切换页签、设置参数、开始/暂停/继续/停止实时审计或导出报告。</li>
</ul>

<h2>四、常用快捷键</h2>
<table>
  <tr><td class="key">Ctrl+1 … Ctrl+7</td><td>切换页签（审计、实时审计、方法比较、参数与成本、数据与标注、文档与结果、AI 联动）</td></tr>
  <tr><td class="key">Ctrl+O</td><td>打开自定义审计输入</td></tr>
  <tr><td class="key">Ctrl+E</td><td>导出当前审计报告</td></tr>
  <tr><td class="key">F1</td><td>打开本使用说明</td></tr>
  <tr><td class="key">Ctrl+Q</td><td>退出程序</td></tr>
</table>

<h2>五、联系方式</h2>
<p>使用问题、缺陷反馈、合作或引用交流，请联系：</p>
<p class="contact"><a href="mailto:{CONTACT_EMAIL}">{CONTACT_EMAIL}</a></p>
<p>反馈时请尽量附上操作步骤、使用的页签与输入文件类型（无需发送敏感内容）；涉及审计结果的疑问，请同时说明方法、<code>B</code>、<code>K</code>、<code>α</code>、<code>H</code> 与 Token 计数器设置，以便复现。</p>
</body>
</html>
"""


class HelpDialog(QDialog):
    """Modal help dialog with copyable contact address."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("使用说明与联系方式")
        self.resize(860, 680)
        self.setMinimumSize(680, 520)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        self.browser.setHtml(HELP_HTML)
        layout.addWidget(self.browser, 1)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.copy_btn = QPushButton("复制邮箱")
        self.copy_btn.clicked.connect(self._copy_email)
        self.close_btn = QPushButton("关闭")
        self.close_btn.setProperty("primary", True)
        self.close_btn.clicked.connect(self.accept)
        row.addWidget(self.copy_btn)
        row.addStretch(1)
        row.addWidget(self.close_btn)
        layout.addLayout(row)

    def _copy_email(self) -> None:
        QApplication.clipboard().setText(CONTACT_EMAIL)
        self.copy_btn.setText("已复制")
        QTimer.singleShot(1500, lambda: self.copy_btn.setText("复制邮箱"))
