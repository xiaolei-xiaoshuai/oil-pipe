# oil-pipe 前后端启动说明

## 结论
- 前端入口：`/Users/Admin/Desktop/oil-pipe/pipeline-react`
- 后端/基础设施入口：`/Users/Admin/Desktop/oil-pipe/pipeline-energy-cloud`
- 智能体服务入口：`/Users/Admin/Desktop/oil-pipe/pipeline-agent`

## 当前机器实测状态
- `5173`：执行 `npm run dev` 后可正常监听，`curl -I http://127.0.0.1:5173` 返回 `200`
- `8080`：已有 Java 进程监听，但 `curl -I http://127.0.0.1:8080` 返回 `403`
- `8101`：当前未监听
- Docker：`docker compose ps` 报错，原因是无法连接 Docker daemon（`/Users/Admin/.colima/default/docker.sock`），需要先把 Colima/Docker 拉起来

## 推荐启动顺序

### 1. 启动 Docker 基础设施
```bash
cd /Users/Admin/Desktop/oil-pipe/pipeline-energy-cloud
docker compose up -d
docker compose ps
```
重点确认这些容器 running：
- MySQL
- Redis
- Nacos
- MinIO
- Milvus

### 2. 编译并启动 Java 后端
```bash
cd /Users/Admin/Desktop/oil-pipe/pipeline-energy-cloud
mvn clean package -DskipTests

java -jar pipeline-gateway/target/pipeline-gateway-1.0.0-SNAPSHOT.jar
java -jar pipeline-auth/target/pipeline-auth-1.0.0-SNAPSHOT.jar
java -jar pipeline-data/target/pipeline-data-1.0.0-SNAPSHOT.jar
java -jar pipeline-calculation/target/pipeline-calculation-1.0.0-SNAPSHOT.jar
```
说明：
- 本地已有 4 个 jar 包，可直接运行，不一定要重新编译
- 如果 8080 已经有一个 Java 进程占着，先确认它是旧网关还是残留进程，避免端口冲突

### 3. 启动 Python 智能体服务
```bash
cd /Users/Admin/Desktop/oil-pipe/pipeline-agent
python main.py
```
或：
```bash
cd /Users/Admin/Desktop/oil-pipe/pipeline-agent
uvicorn src.api.main:app --host 0.0.0.0 --port 8101
```
当前 Vite 代理把 agent 请求转发到 `http://127.0.0.1:8101`，所以本地要按 8101 起。

### 4. 启动前端
```bash
cd /Users/Admin/Desktop/oil-pipe/pipeline-react
npm install
npm run dev
```
打开：
- `http://127.0.0.1:5173`
- 默认账号：`admin / admin123`

## 验证命令
```bash
lsof -nP -iTCP:5173 -sTCP:LISTEN
lsof -nP -iTCP:8080 -sTCP:LISTEN
lsof -nP -iTCP:8101 -sTCP:LISTEN
curl -I http://127.0.0.1:5173
curl -I http://127.0.0.1:8080
curl -s http://127.0.0.1:8101/api/v1/health
```

## 当前已知风险
- Docker daemon 没连上时，Java 微服务注册链路会不稳定（Nacos 是前置依赖）
- 8080 返回 `403` 说明网关在，但业务入口鉴权/登录链路还需要看后端日志，不是单纯前端 URL 错了
- agent 端口必须保持 8101；如果实际起在 8100，前端代理会 502

## 最小可执行路径
如果只想先打开前端页面：
```bash
cd /Users/Admin/Desktop/oil-pipe/pipeline-react
npm run dev
```
如果要把整条业务链路真正跑通：
```bash
cd /Users/Admin/Desktop/oil-pipe/pipeline-energy-cloud
docker compose up -d
java -jar pipeline-gateway/target/pipeline-gateway-1.0.0-SNAPSHOT.jar
java -jar pipeline-auth/target/pipeline-auth-1.0.0-SNAPSHOT.jar
java -jar pipeline-data/target/pipeline-data-1.0.0-SNAPSHOT.jar
java -jar pipeline-calculation/target/pipeline-calculation-1.0.0-SNAPSHOT.jar
```
```bash
cd /Users/Admin/Desktop/oil-pipe/pipeline-agent
python main.py
```
```bash
cd /Users/Admin/Desktop/oil-pipe/pipeline-react
npm run dev
```
