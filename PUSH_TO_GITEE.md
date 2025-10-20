# 推送到Gitee指南

## 当前状态

- ✅ Git提交已完成 (commit: a5ce7d1)
- ✅ 本地master分支领先远程5个提交
- ⚠️ 需要配置Gitee访问凭证

---

## 方法1: 使用SSH密钥（推荐）

### 步骤1: 生成SSH密钥（如果还没有）
```bash
# 检查是否已有SSH密钥
ls -la ~/.ssh/id_*.pub

# 如果没有，生成新密钥
ssh-keygen -t rsa -C "wenjieli0327@163.com"
# 按3次回车使用默认设置

# 查看公钥
cat ~/.ssh/id_rsa.pub
```

### 步骤2: 添加SSH密钥到Gitee
1. 复制上面的公钥内容（ssh-rsa开头）
2. 登录Gitee: https://gitee.com/
3. 进入"设置" -> "SSH公钥"
4. 标题: "服务器密钥" 或任意名称
5. 粘贴公钥内容
6. 点击"确定"

### 步骤3: 切换到SSH远程地址
```bash
cd /root/code/YOLO-World

# 查看当前远程地址
git remote -v

# 更改为SSH地址
git remote set-url origin git@gitee.com:doilion/YOLO-World-Medical.git

# 验证
git remote -v
```

### 步骤4: 推送
```bash
# 首次推送可能需要确认主机
# 输入 yes 继续
git push origin master

# 如果成功，会看到类似输出：
# Enumerating objects: ...
# Counting objects: 100% ...
# Writing objects: 100% ...
# To git@gitee.com:doilion/YOLO-World-Medical.git
#    old_hash..new_hash  master -> master
```

---

## 方法2: 使用Personal Access Token

### 步骤1: 生成Gitee访问令牌
1. 登录Gitee: https://gitee.com/
2. 进入"设置" -> "私人令牌"
3. 点击"生成新令牌"
4. 勾选权限: `projects` (读写)
5. 点击"提交"
6. **复制生成的令牌**（只显示一次！）

### 步骤2: 配置Git使用令牌
```bash
cd /root/code/YOLO-World

# 方法A: 在URL中包含令牌（简单但不太安全）
git remote set-url origin https://YOUR_TOKEN@gitee.com/doilion/YOLO-World-Medical.git

# 替换YOUR_TOKEN为你的实际令牌
```

### 步骤3: 推送
```bash
git push origin master
```

---

## 方法3: 使用Git Credential Helper

### 步骤1: 配置credential helper
```bash
# 使用store模式（密码明文存储，慎用）
git config --global credential.helper store

# 或使用cache模式（内存缓存15分钟）
git config --global credential.helper 'cache --timeout=900'
```

### 步骤2: 首次推送时输入凭证
```bash
git push origin master

# 会提示输入:
# Username for 'https://gitee.com': doilion
# Password for 'https://doilion@gitee.com': YOUR_TOKEN_OR_PASSWORD
```

---

## 快速推送脚本

创建自动化推送脚本：

```bash
cat > /root/code/YOLO-World/push_to_gitee.sh << 'SCRIPT'
#!/bin/bash
# Gitee推送脚本

set -e

echo "======================================================================"
echo "                    推送到Gitee"
echo "======================================================================"
echo ""

cd /root/code/YOLO-World

# 检查是否有未提交的更改
if [[ -n $(git status -s) ]]; then
    echo "⚠️  警告: 有未提交的更改"
    git status -s
    read -p "是否先提交这些更改? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        git add -A
        read -p "请输入提交信息: " commit_msg
        git commit -m "$commit_msg"
    fi
fi

# 显示待推送的提交
echo ""
echo "📋 待推送的提交:"
git log origin/master..HEAD --oneline

echo ""
read -p "确认推送到 origin/master? (y/n) " -n 1 -r
echo

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo ""
    echo "🚀 开始推送..."
    git push origin master
    
    if [ $? -eq 0 ]; then
        echo ""
        echo "✅ 推送成功!"
        echo ""
        echo "查看Gitee仓库:"
        echo "https://gitee.com/doilion/YOLO-World-Medical"
    else
        echo ""
        echo "❌ 推送失败"
        echo ""
        echo "可能的原因:"
        echo "1. 需要配置SSH密钥或访问令牌"
        echo "2. 网络连接问题"
        echo "3. 权限不足"
        echo ""
        echo "请查看 PUSH_TO_GITEE.md 获取详细配置方法"
    fi
else
    echo "取消推送"
fi
SCRIPT

chmod +x /root/code/YOLO-World/push_to_gitee.sh
echo "✅ 推送脚本已创建: push_to_gitee.sh"
```

---

## 验证推送成功

推送成功后，验证：

```bash
# 1. 查看远程分支状态
git branch -vv

# 应该显示: master 与 origin/master 同步

# 2. 访问Gitee查看
# https://gitee.com/doilion/YOLO-World-Medical

# 3. 检查最新提交
# 应该能看到提交信息: "feat: 完成Conch集成和项目清理，添加环境迁移工具"
```

---

## 常见问题

### Q1: SSH连接被拒绝
```
ssh: connect to host gitee.com port 22: Connection refused
```

**解决**: 使用HTTPS方式，或检查防火墙设置

### Q2: 认证失败
```
fatal: Authentication failed
```

**解决**: 
- 重新生成访问令牌
- 检查令牌权限是否包含 `projects`
- 使用SSH密钥方式

### Q3: 推送被拒绝
```
! [rejected]        master -> master (fetch first)
```

**解决**: 远程有新提交，需要先拉取
```bash
git pull origin master --rebase
git push origin master
```

### Q4: 网络超时
```
fatal: unable to access ... : Failed to connect to gitee.com
```

**解决**: 
- 检查网络连接
- 配置git代理（如果使用代理）
- 稍后重试

---

## 推荐配置流程

**最佳实践**（按优先级）：

1. **SSH密钥** ⭐⭐⭐⭐⭐
   - 最安全
   - 一次配置永久使用
   - 不需要输入密码

2. **Personal Access Token** ⭐⭐⭐⭐
   - 相对安全
   - 可以设置过期时间
   - 可以撤销

3. **密码认证** ⚠️ 不推荐
   - Gitee可能已禁用密码认证
   - 安全性较低

---

## 当前待推送内容

**提交数量**: 6个提交  
**最新提交**: a5ce7d1 - feat: 完成Conch集成和项目清理，添加环境迁移工具

**主要更改**:
- ✅ Conch集成完成
- ✅ 环境安装工具
- ✅ 项目清理（净减少4,381行）
- ✅ 文档完善（6份新文档）

**文件统计**: 55个文件，+3,019行，-7,400行

---

## 需要帮助？

如果遇到问题：
1. 查看上面的"常见问题"部分
2. 检查git配置: `git config --list`
3. 测试网络连接: `ping gitee.com`
4. 验证SSH连接: `ssh -T git@gitee.com`

---

**创建时间**: 2025-10-15  
**Git用户**: Doilion (wenjieli0327@163.com)  
**仓库**: https://gitee.com/doilion/YOLO-World-Medical.git
