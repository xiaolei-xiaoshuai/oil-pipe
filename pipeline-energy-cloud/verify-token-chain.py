"""
Sa-Token 跨服务链路验证（配合交接报告-前端请求失败与微服务Token问题.md）

前置：
  - MySQL(root/213214, 库 pipeline_cloud)、Redis、Nacos 在跑
  - 用 JDK 17 编译 + 启动，且启动带 --PIPELINE_DB_PASSWORD=213214
  - auth(9200) / data(9400) / calculation(9500) 都已启动

验证：登录拿 token → 带 satoken header 访问 data/calculation 业务接口，
      期望 code=200（而非 code=500 "未能读取到有效 token"）。

运行：python3 verify-token-chain.py
"""

import json
import urllib.error
import urllib.request

AUTH = "http://127.0.0.1:9200"
DATA = "http://127.0.0.1:9400"
CALC = "http://127.0.0.1:9500"


def call(url, data=None, token=None, method="POST"):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["satoken"] = token
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300]


def main():
    ok = True

    # 1. 登录
    status, body = call(f"{AUTH}/auth/login", {"username": "admin", "password": "admin123"})
    token = None
    if isinstance(body, dict):
        token = (body.get("data") or {}).get("token")
    login_ok = isinstance(body, dict) and body.get("code") == 200 and bool(token)
    print(f"[{'PASS' if login_ok else 'FAIL'}] 登录 /auth/login → code={body.get('code') if isinstance(body,dict) else status}, token={'拿到' if token else '无'}")
    ok &= login_ok
    if not token:
        print("  没拿到 token，后续跳过")
        return 1

    # 2. data 业务接口（无 token 应被拒，带 token 应 200）
    status, body = call(f"{DATA}/project/list", method="GET")
    no_token_ok = not (isinstance(body, dict) and body.get("code") == 200)
    print(f"[{'PASS' if no_token_ok else 'FAIL'}] data 无 token 被拒 → {str(body)[:80]}")

    status, body = call(f"{DATA}/project/list", token=token, method="GET")
    data_ok = isinstance(body, dict) and body.get("code") == 200
    print(f"[{'PASS' if data_ok else 'FAIL'}] data 带 token → code={body.get('code') if isinstance(body,dict) else status}, msg={body.get('msg') if isinstance(body,dict) else ''}")
    ok &= data_ok

    # 3. calculation 业务接口
    status, body = call(f"{CALC}/calculation/history/page", token=token, method="GET")
    calc_ok = isinstance(body, dict) and body.get("code") == 200
    print(f"[{'PASS' if calc_ok else 'FAIL'}] calc 带 token → code={body.get('code') if isinstance(body,dict) else status}, msg={body.get('msg') if isinstance(body,dict) else ''}")
    ok &= calc_ok

    print("\n结论:", "PASS — Sa-Token 跨服务链路打通" if ok else "FAIL — 仍有失败项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
