"""Windows 通知中心：别的程序弹出的通知。

用系统自带的 Windows PowerShell 读取，不用装别的东西。只能看到进了通知中心的通知；
有的程序自己画弹窗，不经过系统，这里就收不到。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from collections.abc import Callable
from typing import Any

from ..events import Event

# 只用单引号，免得传参时转义出错。启动前已有的通知不算新信号
_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
function Say($o) { [Console]::Out.WriteLine((ConvertTo-Json $o -Compress)); [Console]::Out.Flush() }
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.UI.Notifications.Management.UserNotificationListener, Windows.UI.Notifications, ContentType = WindowsRuntime]
$asTask = [WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
  $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
function Wait-Op($op, $type) { $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(); $t.Result }
$listener = [Windows.UI.Notifications.Management.UserNotificationListener]::Current
$access = Wait-Op ($listener.RequestAccessAsync()) ([Windows.UI.Notifications.Management.UserNotificationListenerAccessStatus])
if ($access -ne 'Allowed') { Say @{ error = 'denied' }; exit }
$listType = [Collections.Generic.IReadOnlyList[Windows.UI.Notifications.UserNotification]]
$seen = $null
while (Get-Process -Id PARENT -ErrorAction SilentlyContinue) {
  $all = @(Wait-Op ($listener.GetNotificationsAsync([Windows.UI.Notifications.NotificationKinds]::Toast)) $listType)
  $ids = New-Object 'Collections.Generic.HashSet[uint32]'
  foreach ($n in $all) {
    [void]$ids.Add($n.Id)
    if ($null -eq $seen -or $seen.Contains($n.Id)) { continue }
    $app = ''; try { $app = $n.AppInfo.DisplayInfo.DisplayName } catch {}
    $lines = @()
    try { $lines = @($n.Notification.Visual.Bindings | ForEach-Object { $_.GetTextElements() } | ForEach-Object { $_.Text }) } catch {}
    Say @{ id = $n.Id; at = $n.CreationTime.ToUnixTimeMilliseconds() / 1000; app = $app; lines = @($lines) }
  }
  if ($null -eq $seen) { Say @{ ready = $ids.Count } }
  $seen = $ids
  Start-Sleep -Milliseconds 500
}
"""

# 判断方式随来源不同：聊天里人名没有信息量，邮件和应用通知要看是谁发的
_KINDS = (
    ("mail", re.compile(r"邮件|邮箱|outlook|mail", re.I)),
    ("im", re.compile(r"微信|wechat|weixin|(?<![a-z])(?:qq(?!音乐|浏览器)|tim)(?![a-z])|钉钉|dingtalk|飞书|feishu|(?<![a-z])lark|teams|slack|telegram|discord|whatsapp", re.I)),
    ("calendar", re.compile(r"日历|calendar", re.I)),
)
_SAID_BY = re.compile(r"^(?!\d+[:：]\d|https?:)([^:：\s][^:：]{0,19})[:：]\s*(?=\S)")


def to_event(raw: dict[str, Any]) -> Event | None:
    """通知第一行一般是标题，其余是正文。没有文字的通知返回 None。"""
    app = raw.get("app") or "未知应用"
    lines = [t.strip() for t in raw.get("lines") or [] if t and t.strip()]
    if not lines:
        return None
    source = next((s for s, names in _KINDS if names.search(app)), "phone")  # phone 指应用通知，不分手机还是电脑
    title, body = lines[0], " ".join(lines[1:])
    channel, sender, text = app, app, " ".join(lines)
    if source in ("im", "mail") and body:
        channel, sender, text = title, title, body
        if source == "im" and (m := _SAID_BY.match(body)):  # 群消息的正文常写成“张三：内容”
            sender, text = m[1], body[m.end() :]
    return Event(
        id=f"toast-{raw['id']}-{raw['at']:.0f}",
        ts=raw["at"],
        source=source,
        kind="notification" if source == "phone" else "message",
        channel=channel,
        sender=sender,
        summary=text,
        attrs={"app": app, "device": "pc"},
    )


class Notifications:
    title = "电脑通知"

    def run(self, emit: Callable[[Event], None], stop: threading.Event) -> None:
        if os.name != "nt":
            raise RuntimeError("只支持 Windows")
        script = _SCRIPT.replace("PARENT", str(os.getpid()))
        p = subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW,
        )  # fmt: skip
        threading.Thread(target=lambda: (stop.wait(), p.kill()), daemon=True).start()
        for line in p.stdout:
            raw = json.loads(line)
            if "error" in raw:
                raise PermissionError("系统没允许读取通知，请在“设置 → 隐私和安全性 → 通知”里打开")
            if "id" in raw and (e := to_event(raw)):
                emit(e)
        if not stop.is_set():
            raise RuntimeError(p.stderr.read().strip()[-300:] or "读取通知的程序意外退出")
