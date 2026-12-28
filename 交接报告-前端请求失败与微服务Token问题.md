# 交接报告：前端"请求失败" / 微服务 Token 校验问题

> 日期：2026-12-20
> 交给：接手同事（**请单独开一个分支做**，不要在主分支改）
> 状态：已定位根因，未修复。本报告写清楚"问题是什么、为什么、怎么修、怎么验证"。

---

## 一、要解决的问题（一句话）

前端登录后，数据管理、计算分析等页面全部显示"请求失败"——业务接口返回 `{"code":500,"msg":"未能读取到有效 token"}`。登录本身是成功的，但后续请求带上的 token 在业务服务里读不到。

---

## 二、现象（复现步骤）

1. 打开前端 `http://localhost:5173`，用 `admin / admin123` 登录 → **登录成功**，跳到 dashboard
2. 打开"数据管理"或"计算分析"页面 → 列表为空 / 提示"请求失败"
3. 抓接口会发现：HTTP 状态码是 200，但响应体是：
   ```json
   {"code": 500, "msg": "未能读取到有效 token", "data": null}
   ```
4. 涉及接口（经 gateway 8081 转发）：
   - `/project/list`、`/pipeline/list`、`/pump-station/list`、`/oil-property/list`（data 服务 9400）
   - `/calculation/history/page`、`/calculation/statistics/overview`（calculation 服务 9500）
   - `/knowledge/stats`、`/knowledge/documents`（data 服务 9400）
   - `/graph/query`、`/knowledge/search`（agent 8101，不走 sa-token，可能正常）

---

## 三、根因（已定位，不要重复排查）

### 架构现状
- **登录在 auth 服务（9200）做**：用了 Sa-Token，登录成功后 token 存进 **Redis（localhost:6379, database 0）**
- **gateway（8081）** 用 `SaReactorFilter` 校验 token（配置在 `pipeline-gateway/src/main/java/com/pipeline/gateway/config/SaTokenConfigure.java`，白名单 `/auth/**`）
- **业务服务 data（9400）/ calculation（9500）** 收到请求时也要读 token 做校验

### 问题所在
| 服务 | sa-token 依赖 | Redis 配置 | 结果 |
|---|---|---|---|
| gateway | ✅ 有（pom.xml 1 处） | ✅ localhost:6379 | 能校验 |
| auth | ✅ 有 | ✅ localhost:6379 | 登录能写 token |
| **data** | ❌ **没有** | ❌ **没有** | **读不到 token → 返回"未能读取到有效 token"** |
| **calculation** | ❌ **没有** | ✅ 有 | **读不到 token（缺 sa-token 依赖）** |

**结论**：data 和 calculation 服务没有引入 Sa-Token 的 Redis 集成依赖（如 `sa-token-redis-template` / `sa-token-reactor-spring-boot-starter` 对应版本），所以网关转发的 token 到了这两个服务后无法从 Redis 中读取，业务码返回 500。

**这解释了"请求失败"**：登录成功 → 前端带着 token 访问数据/计算页面 → 请求到 data/calculation → 读不到 token → 业务 500 → 页面提示失败。

---

## 四、怎么修（推荐方案）

### 方案 A：给 data / calculation 补齐 Sa-Token Redis 集成（正规修法）

1. 修改 `pipeline-data/pom.xml` 和 `pipeline-calculation/pom.xml`，加入与 gateway/auth 相同版本的 Sa-Token Redis 依赖：
   ```xml
   <!-- 版本对齐 gateway/auth 的 pom.xml，先看它们用的哪个 -->
   <dependency>
     <groupId>cn.dev33</groupId>
     <artifactId>sa-token-redis-template</artifactId>
     <version>${sa-token.version}</version>
   </dependency>
   ```
   注：具体 artifactId 以 gateway/auth 的 pom.xml 实际使用的为准（可能还需要 `sa-token-spring-boot3-starter` 等），**照抄 gateway/auth 的依赖组合最稳**。

2. 在 `pipeline-data/src/main/resources/application.yml` 和 `pipeline-calculation/.../application.yml` 加上：
   ```yaml
   spring:
     redis:
       host: localhost
       port: 6379
       database: 0
   sa-token:
     token-name: satoken
     timeout: 2592000
     activity-timeout: -1
     is-concurrent: true
     is-share: false
     token-style: uuid
     is-log: false
   ```
   （照抄 `pipeline-auth/src/main/resources/application.yml` 的 `sa-token` 段 + `spring.redis` 段，保持一致）

3. 如果项目用了 Sa-Token 的 Redis Dao 实现，确认有个 `@Bean SaTokenDao` 的 Redis 实现配置类（看 gateway/auth 有没有自定义 SaTokenDao；有就照抄到 data/calculation）。

4. 重新编译两个服务：
   ```bash
   cd pipeline-energy-cloud
   mvn clean package -DskipTests -pl pipeline-data,pipeline-calculation -am
   ```

5. 用新 jar 重启 data（9400）和 calculation（9500）。

6. 验证（见第六节）。

### 方案 B：本地演示快速绕过（不推荐用于生产，仅临时看效果）

在 gateway 的 SaTokenConfigure 里把业务路径加入白名单（`/project/**`、`/pipeline/**`、`/pump-station/**`、`/oil-property/**`、`/calculation/**`、`/knowledge/**`），让 gateway 不校验、业务服务也不校验。但这样等于关掉鉴权，只适合临时演示。**正规交付请用方案 A。**

---

## 五、当前环境状态（接手时先确认这些服务还活着）

| 服务 | 地址 | 说明 |
|---|---|---|
| 前端 | `http://localhost:5173` | Vite，代理 gateway 指向 8081（`.env.local`） |
| gateway（我们的） | `http://localhost:8081` | 用 `SERVER_PORT=8081` 起的（8080 被 vtr 项目占着） |
| auth | 9200 | 需用 `SPRING_DATASOURCE_PASSWORD=213214` + `allowPublicKeyRetrieval=true` 起 |
| system | 9300 | `SERVER_PORT=9300` |
| data | 9400 | 需用 `SPRING_DATASOURCE_PASSWORD=213214` + `allowPublicKeyRetrieval=true` 起 |
| calculation | 9500 | 正常 |
| Nacos | 8848 | docker 容器 `pipeline-nacos`，auth=false + 全套 auth 环境变量 |
| MySQL | 3306 | **系统级**，root 密码 `213214`（见 `~/.my.cnf`），库 `pipeline_cloud` |
| Redis | 6379 | 系统级，database 0 |
| pipeline-agent | 8101 | 我们的 AI 后端（8100 被别的项目占了） |
| Milvus Lite | 19530 | `.venv/bin/milvus-lite server --data-dir ./milvus_lite_data` |
| Gemma 4 | 8199 | oMLX，掉了用 `omlx start` |

### 起服务的注意事项（踩过的坑）
1. **8080 被 vtr 项目占用**：我们的 gateway 必须用 8081，前端 `.env.local` 的 `VITE_GATEWAY_TARGET=http://localhost:8081`
2. **MySQL 密码不是 root/root**：系统 MySQL 的 root 密码是 `213214`，Java 服务要用 `SPRING_DATASOURCE_PASSWORD=213214` + JDBC URL 加 `allowPublicKeyRetrieval=true`
3. **Nacos 是 latest 镜像（arm64 兼容）**：必须带全套 auth 环境变量（`NACOS_AUTH_TOKEN` / `NACOS_AUTH_IDENTITY_KEY` / `NACOS_AUTH_IDENTITY_VALUE`），且 `NACOS_AUTH_ENABLE=false`；否则容器起不来或 Java 服务注册报 401
4. **端口写反过**：源码里 auth 原配 9300、system 原配 9201（已改为 auth=9200、system=9300，但**jar 是旧的，需用 `SERVER_PORT` 环境变量覆盖**，源码改动未重新编译）

---

## 六、怎么验证修好了

用这个脚本（或等效的 curl）探测，所有接口应返回业务码 200 而不是 500：

```bash
TOKEN=$(curl -s -X POST http://localhost:8081/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"admin123"}' | python3 -c "import json,sys; print(json.load(sys.stdin)['data']['access_token'])")

for p in /project/list /pipeline/list /pump-station/list /oil-property/list \
         /calculation/history/page /calculation/statistics/overview /knowledge/stats; do
  echo "--- $p"
  curl -s -H "Authorization: Bearer $TOKEN" "http://localhost:8081$p"
done
```

**通过标准**：每个接口的响应 `"code": 200`（不是 500，`msg` 不是"未能读取到有效 token"）。

前端验证：登录 → 数据管理各页面能列出数据（当前业务库是空的，列表为空是正常的，但不能报"请求失败"）；计算分析页面能正常调接口。

---

## 七、其他已知问题（不在本次修复范围，但接手时知道一下）

1. **智能对话答案串了**：前端 `/ai/chat` 问"机械密封泄漏"，agent 流式输出的是一串无关测试问题（"泵组 P-102 额定功率…"等），且"分析中"不结束。检索接口 `/api/v1/knowledge/search`（8101 直调）是**正确的**（能命中 G-E1 处置规程），所以问题在 agent 的 LangGraph 编排或 Gemma 生成环节，与 token 问题无关。
2. **仪表盘数据为空**：MySQL `pipeline_cloud` 库里只有 admin 用户，没有项目/管道/泵站业务数据，所以总览显示 0。需通过数据管理页面录入，或跑种子数据脚本。
3. **C 项表格切块失败已回滚**：之前试过把表格改成"带标签"格式，bge 向量模型对这种文本相似度只有 0.016（正常 0.7+），已 git checkout 回滚。表格/公式类检索的天花板在**向量模型**（需换 bge-m3 等），不在切块。
4. **SMART 组件配置已固化**（`.env`）：关 multi_query/decompose/hyde，开 graph + rerank，max_docs=8，HITL=5s。14 条评测 13/14 命中，F1 0.772。不要轻易改这些开关。

---

## 八、交接清单（给接手人的 TODO）

- [ ] 开独立分支：`git checkout -b fix/satoken-redis-data-calculation`
- [ ] data / calculation 的 pom.xml 加 Sa-Token Redis 依赖（版本对齐 gateway/auth）
- [ ] data / calculation 的 application.yml 加 `spring.redis` + `sa-token` 配置
- [ ] 如有自定义 SaTokenDao，照抄到两个服务
- [ ] `mvn clean package -DskipTests -pl pipeline-data,pipeline-calculation -am`
- [ ] 用新 jar 重启 data/calculation（注意 MySQL 密码 213214 + allowPublicKeyRetrieval）
- [ ] 跑第六节验证脚本，确认所有接口业务码 200
- [ ] 前端确认数据管理/计算分析页面不再"请求失败"
- [ ] 提交 MR，不要直接推主分支

---

## 九、一句话总结

**登录（auth）能写 token 到 Redis，但 data/calculation 没装 Sa-Token 的 Redis 集成依赖，读不到 token，所以前端所有数据/计算请求都返回业务 500"未能读取到有效 token"。给这两个服务补齐依赖 + 配置，重新编译，即可解决。**
