#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app.py —— osgb2gs Windows 桌面工具（tkinter，标准库 GUI，无额外 GUI 依赖）

功能：
  - 选择 OSGB 数据集文件夹 / metadata.xml / 单个 .osgb（也支持带纹理 .obj 测试）
  - 设置输出目录、采样间距、最大高斯数、输出 .ply/.sog、OSGB 读取后端
    （默认纯 Python 解析，无需 osgconv；osgconv 仅作回退）
  - 后台线程转换，日志窗口 + 状态显示，防重复点击
  - 「查看高斯模型」：启动本地静态服务，在浏览器打开 viewer.html 并自动加载结果
  - 「打开输出文件夹」

运行（开发版）：python app.py    或双击 启动工具.bat
打包：见 build_windows.bat（需在 Windows 上运行）
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import osgb2gs


def app_dir() -> Path:
    """程序所在目录（PyInstaller 打包后为 exe 所在目录）。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resource_path(name: str) -> Path:
    """资源文件路径：优先 PyInstaller 解包目录，其次程序目录。"""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass and (Path(meipass) / name).is_file():
        return Path(meipass) / name
    return app_dir() / name


# --------------------------------------------------------------------------
# 本地静态服务：/viewer.html + /model/<文件名>（仅 basename，防路径穿越）
# --------------------------------------------------------------------------

class ViewerServer:
    def __init__(self) -> None:
        self.httpd: ThreadingHTTPServer | None = None
        self.port: int | None = None
        self.model_dir: Path | None = None

    def ensure_started(self) -> int:
        if self.httpd is not None:
            return self.port  # type: ignore[return-value]
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # 静默
                pass

            def do_GET(self):  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                path = urllib.parse.unquote(parsed.path)
                if path in ("/", "/viewer.html"):
                    self._send_file(resource_path("viewer.html"), "text/html; charset=utf-8")
                elif path == "/playcanvas.mjs":
                    # Bundled locally so the viewer works offline / when shared.
                    self._send_file(resource_path("playcanvas.mjs"),
                                    "text/javascript; charset=utf-8")
                elif path.startswith("/model/") and outer.model_dir is not None:
                    name = Path(path[len("/model/"):]).name  # 只取文件名
                    target = outer.model_dir / name
                    if target.is_file():
                        self._send_file(target, "application/octet-stream")
                    else:
                        self.send_error(404, "model not found")
                else:
                    self.send_error(404, "not found")

            def _send_file(self, fp: Path, ctype: str) -> None:
                try:
                    size = fp.stat().st_size
                except OSError:
                    self.send_error(404, "not found")
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(size))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with open(fp, "rb") as fh:
                    while True:
                        chunk = fh.read(1024 * 1024)
                        if not chunk:
                            break
                        self.wfile.write(chunk)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self.port

    def open_viewer(self, model_file: Path | None) -> str:
        port = self.ensure_started()
        url = f"http://127.0.0.1:{port}/viewer.html"
        if model_file is not None and model_file.is_file():
            self.model_dir = model_file.parent
            url += "?file=" + urllib.parse.quote(f"/model/{model_file.name}")
        webbrowser.open(url)
        return url


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------

class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("OSGB 转高斯泼溅工具 · osgb2gs")
        self.geometry("860x680")
        self.minsize(760, 560)
        self.msg_queue: queue.Queue = queue.Queue()
        self.converting = False
        self.last_result: osgb2gs.ConvertResult | None = None
        self.viewer = ViewerServer()
        self._build_ui()
        self._sync_backend_ui()
        self.after(100, self._poll_queue)

    # ---------- 界面 ----------
    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 4}
        frm = ttk.Frame(self, padding=12)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(1, weight=1)

        ttk.Label(frm, text="输入（OSGB 数据集 / metadata.xml / .osgb / .obj）:").grid(
            row=0, column=0, sticky="w", **pad)
        self.input_var = tk.StringVar()
        ttk.Entry(frm, textvariable=self.input_var).grid(row=0, column=1, sticky="ew", **pad)
        btns = ttk.Frame(frm)
        btns.grid(row=0, column=2, **pad)
        ttk.Button(btns, text="选择文件夹", command=self._pick_input_dir).pack(side="left", padx=2)
        ttk.Button(btns, text="选择文件", command=self._pick_input_file).pack(side="left", padx=2)

        ttk.Label(frm, text="输出目录:").grid(row=1, column=0, sticky="w", **pad)
        self.output_var = tk.StringVar(value=str(Path.home() / "osgb2gs-output"))
        ttk.Entry(frm, textvariable=self.output_var).grid(row=1, column=1, sticky="ew", **pad)
        ttk.Button(frm, text="选择目录", command=self._pick_output_dir).grid(row=1, column=2, **pad)

        ttk.Label(frm, text="输出文件名（不含扩展名，留空自动）:").grid(
            row=2, column=0, sticky="w", **pad)
        self.name_var = tk.StringVar()
        ttk.Entry(frm, textvariable=self.name_var).grid(row=2, column=1, sticky="ew", **pad)

        opts = ttk.LabelFrame(frm, text="转换参数", padding=8)
        opts.grid(row=3, column=0, columnspan=3, sticky="ew", **pad)
        opts.columnconfigure(1, weight=1)
        opts.columnconfigure(3, weight=1)

        ttk.Label(opts, text="采样间距（米，越小越接近原模型）:").grid(row=0, column=0, sticky="w", **pad)
        self.spacing_var = tk.StringVar(value="0.05")
        ttk.Entry(opts, textvariable=self.spacing_var, width=12).grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(opts, text="最大高斯数（0=不限）:").grid(row=0, column=2, sticky="w", **pad)
        self.maxg_var = tk.StringVar(value="3000000")
        ttk.Entry(opts, textvariable=self.maxg_var, width=14).grid(row=0, column=3, sticky="w", **pad)

        self.ply_var = tk.BooleanVar(value=True)
        self.sog_var = tk.BooleanVar(value=True)
        self.yup_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="输出 .ply", variable=self.ply_var).grid(row=1, column=0, sticky="w", **pad)
        ttk.Checkbutton(opts, text="输出 .sog（需 Node + splat-transform）",
                        variable=self.sog_var).grid(row=1, column=1, sticky="w", **pad)
        ttk.Checkbutton(opts, text="Y-up 坐标（默认保持航测 Z-up）",
                        variable=self.yup_var).grid(row=1, column=2, columnspan=2, sticky="w", **pad)

        ttk.Label(opts, text="裁裙边 min-z（本地坐标，留空不裁）:").grid(row=2, column=0, sticky="w", **pad)
        self.minz_var = tk.StringVar()
        ttk.Entry(opts, textvariable=self.minz_var, width=12).grid(row=2, column=1, sticky="w", **pad)
        ttk.Label(opts, text="瓦片边缘裙边下垂时按地面高程填，如 10").grid(
            row=2, column=2, columnspan=2, sticky="w", **pad)

        ttk.Label(opts, text="OSGB 读取后端:").grid(row=3, column=0, sticky="w", **pad)
        self.backend_var = tk.StringVar(value="纯 Python 解析（默认，无需 osgconv）")
        self.backend_box = ttk.Combobox(
            opts, textvariable=self.backend_var, state="readonly",
            values=["纯 Python 解析（默认，无需 osgconv）",
                    "osgconv 回退（需 osgconv.exe）"])
        self.backend_box.grid(row=3, column=1, columnspan=3, sticky="ew", **pad)
        self.backend_box.bind("<<ComboboxSelected>>",
                              lambda _e: self._sync_backend_ui())

        ttk.Label(opts, text="osgconv.exe 路径（仅回退时用）:").grid(row=4, column=0, sticky="w", **pad)
        self.osgconv_var = tk.StringVar()
        self.osgconv_entry = ttk.Entry(opts, textvariable=self.osgconv_var)
        self.osgconv_entry.grid(row=4, column=1, columnspan=2, sticky="ew", **pad)
        self.osgconv_btn = ttk.Button(opts, text="浏览", command=self._pick_osgconv)
        self.osgconv_btn.grid(row=4, column=3, **pad)
        self.osgconv_hint = ttk.Label(opts, text="", foreground="#666666")
        self.osgconv_hint.grid(row=5, column=0, columnspan=4, sticky="w", padx=8)

        actions = ttk.Frame(frm)
        actions.grid(row=4, column=0, columnspan=3, sticky="ew", **pad)
        self.start_btn = ttk.Button(actions, text="开始转换", command=self._start_convert)
        self.start_btn.pack(side="left", padx=4)
        ttk.Button(actions, text="查看高斯模型", command=self._open_viewer).pack(side="left", padx=4)
        ttk.Button(actions, text="打开输出文件夹", command=self._open_output_dir).pack(side="left", padx=4)
        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(actions, textvariable=self.status_var).pack(side="left", padx=12)

        self.progress = ttk.Progressbar(frm, mode="indeterminate")
        self.progress.grid(row=5, column=0, columnspan=3, sticky="ew", **pad)

        ttk.Label(frm, text="日志:").grid(row=6, column=0, sticky="w", padx=8)
        self.log_text = scrolledtext.ScrolledText(frm, height=16, state="disabled",
                                                  font=("Consolas", 10))
        self.log_text.grid(row=7, column=0, columnspan=3, sticky="nsew", padx=8, pady=4)
        frm.rowconfigure(7, weight=1)

    # ---------- 选择器 ----------
    def _pick_input_dir(self) -> None:
        d = filedialog.askdirectory(
            title="选择数据集文件夹（直接选 Production 文件夹即可，也可选 Data 或单个 Tile）")
        if d:
            self.input_var.set(d)

    def _pick_input_file(self) -> None:
        f = filedialog.askopenfilename(
            title="选择 metadata.xml / .osgb / .obj",
            filetypes=[("OSGB / OBJ / metadata", "*.osgb *.obj metadata.xml"),
                       ("所有文件", "*.*")])
        if f:
            self.input_var.set(f)

    def _pick_output_dir(self) -> None:
        d = filedialog.askdirectory(title="选择输出目录")
        if d:
            self.output_var.set(d)

    def _pick_osgconv(self) -> None:
        f = filedialog.askopenfilename(
            title="选择 osgconv.exe",
            filetypes=[("osgconv", "osgconv.exe osgconv"), ("所有文件", "*.*")])
        if f:
            self.osgconv_var.set(f)
            self.osgconv_hint.config(text=f"已指定: {f}")

    def _backend(self) -> str:
        return "osgconv" if self.backend_var.get().startswith("osgconv") else "pure"

    def _sync_backend_ui(self) -> None:
        use_osgconv = self._backend() == "osgconv"
        state = "normal" if use_osgconv else "disabled"
        self.osgconv_entry.config(state=state)
        self.osgconv_btn.config(state=state)
        if not use_osgconv:
            self.osgconv_hint.config(
                text="纯 Python 解析：直接读 .osgb，不需要 osgconv / OpenSceneGraph。")
        else:
            self._detect_osgconv()

    def _detect_osgconv(self) -> None:
        found = osgb2gs.find_osgconv(None)
        if found:
            if not self.osgconv_var.get().strip():
                self.osgconv_var.set(found)
            self.osgconv_hint.config(text=f"已自动找到 osgconv: {found}")
        else:
            self.osgconv_hint.config(
                text="未找到 osgconv：回退后端需要它。可把 osgconv.exe 及依赖 DLL "
                     "放到程序目录 bin/ 下，或在此手动指定；纯解析后端不需要。")

    # ---------- 日志 / 状态（线程安全：经队列回主线程）----------
    def _log(self, msg: str) -> None:
        self.msg_queue.put(("log", msg))

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == "log":
                    self.log_text.config(state="normal")
                    self.log_text.insert("end", payload + "\n")
                    self.log_text.see("end")
                    self.log_text.config(state="disabled")
                elif kind == "status":
                    self.status_var.set(payload)
                elif kind == "done":
                    self._on_convert_done(payload)
                elif kind == "error":
                    self._on_convert_error(payload)
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    # ---------- 转换 ----------
    def _start_convert(self) -> None:
        if self.converting:
            return
        input_path = self.input_var.get().strip()
        if not input_path or not Path(input_path).exists():
            messagebox.showwarning("提示", "请先选择存在的输入：OSGB 数据集文件夹、"
                                           "metadata.xml、单个 .osgb 或带纹理 .obj。")
            return
        if not self.ply_var.get() and not self.sog_var.get():
            messagebox.showwarning("提示", "请至少勾选一种输出格式（.ply / .sog）。")
            return
        try:
            spacing = float(self.spacing_var.get())
            max_g = int(self.maxg_var.get())
            if spacing <= 0 or max_g < 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("提示", "采样间距须为正数，最大高斯数为非负整数。")
            return

        out_dir = Path(self.output_var.get().strip() or ".")
        name = self.name_var.get().strip()
        if not name:
            p = Path(input_path)
            name = p.resolve().parent.name if p.name.lower() == "metadata.xml" else (
                p.resolve().name if p.is_dir() else p.stem)
        out_ply = out_dir / f"{name}.ply"

        args = osgb2gs.build_parser().parse_args([input_path])
        args.output = str(out_ply)
        args.spacing = spacing
        args.max_gaussians = max_g
        args.sog = bool(self.sog_var.get())
        args.y_up = bool(self.yup_var.get())
        args.backend = self._backend()
        args.osgconv = self.osgconv_var.get().strip() or None
        minz_text = self.minz_var.get().strip()
        try:
            args.min_z = float(minz_text) if minz_text else None
        except ValueError:
            messagebox.showwarning("提示", "裁裙边 min-z 须为数字或留空。")
            return
        keep_ply = bool(self.ply_var.get())

        self.converting = True
        self.start_btn.config(state="disabled")
        self.progress.start(12)
        self.status_var.set("转换中…（大模型可能需要几分钟）")
        self._log(f"开始转换: {input_path} -> {out_ply}"
                  f"（间距 {spacing} m，上限 {max_g:,}，"
                  f"ply={keep_ply} sog={args.sog} y_up={args.y_up} "
                  f"backend={args.backend}）")
        threading.Thread(target=self._convert_worker,
                         args=(args, keep_ply), daemon=True).start()

    def _convert_worker(self, args, keep_ply: bool) -> None:
        osgb2gs.LOG_HOOK = self._log
        try:
            result = osgb2gs.run(args, progress=lambda m: self.msg_queue.put(("status", m)))
            if not keep_ply and result.sog_path is not None:
                # 用户只要 .sog：.ply 只是中间产物，删掉（sidecar JSON 保留）
                result.ply_path.unlink(missing_ok=True)
                self._log(f"已按设置删除中间 .ply，只保留 {result.sog_path.name}")
            self.msg_queue.put(("done", result))
        except Exception as e:  # noqa: BLE001
            self.msg_queue.put(("error", str(e)))
        finally:
            osgb2gs.LOG_HOOK = None

    def _finish_ui(self) -> None:
        self.converting = False
        self.start_btn.config(state="normal")
        self.progress.stop()

    def _on_convert_done(self, result: osgb2gs.ConvertResult) -> None:
        self._finish_ui()
        self.last_result = result
        self.status_var.set(f"完成：{result.gaussian_count:,} 个高斯，"
                            f"有效间距 {result.effective_spacing:.4f} m")
        files = [str(result.ply_path)] if result.ply_path.is_file() else []
        if result.sog_path:
            files.append(str(result.sog_path))
        self._log("转换完成 ✔  " + "；".join(files))
        if messagebox.askyesno("转换完成",
                               f"共 {result.gaussian_count:,} 个高斯。\n"
                               "现在打开查看器看效果吗？"):
            self._open_viewer()

    def _on_convert_error(self, msg: str) -> None:
        self._finish_ui()
        self.status_var.set("转换失败，详见日志")
        self._log("[失败] " + msg)
        messagebox.showerror("转换失败", msg)

    # ---------- 查看器 / 输出文件夹 ----------
    def _open_viewer(self) -> None:
        model: Path | None = None
        if self.last_result is not None:
            # 优先 .sog（小、加载快），其次 .ply
            if self.last_result.sog_path and self.last_result.sog_path.is_file():
                model = self.last_result.sog_path
            elif self.last_result.ply_path.is_file():
                model = self.last_result.ply_path
        if model is None:
            f = filedialog.askopenfilename(
                title="选择要查看的高斯模型（取消则打开空查看器，可拖入文件）",
                filetypes=[("高斯模型", "*.sog *.ply"), ("所有文件", "*.*")])
            if f:
                model = Path(f)
        try:
            url = self.viewer.open_viewer(model)
            self._log(f"查看器已在浏览器打开: {url}"
                      + (f"（自动加载 {model.name}）" if model else "（请把 .ply/.sog 拖进窗口）"))
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("打开查看器失败", str(e))

    def _open_output_dir(self) -> None:
        out_dir = Path(self.output_var.get().strip() or ".")
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(out_dir)  # noqa: S606 - Windows 桌面工具的正常用法
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(out_dir)])
            else:
                subprocess.Popen(["xdg-open", str(out_dir)])
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("打开文件夹失败", str(e))


def main() -> None:
    if sys.platform.startswith("win"):
        try:  # 高 DPI 下界面不糊
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            pass
    App().mainloop()


if __name__ == "__main__":
    main()
