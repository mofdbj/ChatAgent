"""文件上传与知识库入库接口"""

from __future__ import annotations

from datetime import datetime
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from loguru import logger
from pathlib import Path

from backend.core.config import get_settings

router = APIRouter(tags=["files"])


@router.post("/api/upload")
async def upload_file(request: Request, file: UploadFile = File(...)) -> dict:
    """上传文件到知识库

    校验文件类型和大小后保存到本地，然后分割文档并向量化存入 Milvus。
    """
    container = request.app.state.container
    settings = get_settings()

    try:
        # 校验扩展名
        ext = Path(file.filename).suffix.lstrip(".").lower()
        if ext not in settings.file.allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件类型 .{ext}，仅允许: {', '.join(settings.file.allowed_extensions)}",
            )

        # 读取内容
        content = await file.read()
        file_size = len(content)
        if file_size > settings.file.max_file_size:
            raise HTTPException(
                status_code=400,
                detail=f"文件过大 ({file_size / 1024 / 1024:.1f}MB)，最大允许 {settings.file.max_file_size / 1024 / 1024:.0f}MB",
            )

        if file_size == 0:
            raise HTTPException(status_code=400, detail="文件内容为空")

        # 保存到本地
        upload_dir = Path(settings.file.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        file_path = upload_dir / file.filename
        file_path.write_bytes(content)
        saved_path = str(file_path.resolve())

        logger.info(f"文件保存成功 | filename={file.filename}, size={file_size}")

        # 解码文本
        try:
            text_content = content.decode("utf-8")
        except UnicodeDecodeError:
            file_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="文件编码错误，仅支持 UTF-8")

        # 分割 → 向量化 → 存入 Milvus
        chunk_count = 0
        try:
            splitter = container.splitter
            docs = splitter.split(text_content, saved_path)
            if docs:
                texts = [d.page_content for d in docs]
                metadatas = [
                    {k: v for k, v in d.metadata.items()} for d in docs
                ]
                ids = container.milvus_store.add_documents(texts, metadatas)
                chunk_count = len(ids)
                logger.info(
                    f"文件向量化入库完成 | filename={file.filename}, chunks={chunk_count}"
                )
        except Exception as e:
            logger.error(f"向量化入库失败 | filename={file.filename}: {e}")
            # 文件已保存，向量化失败不阻塞响应

        return {
            "status": "ok",
            "filename": file.filename,
            "path": saved_path,
            "size": file_size,
            "chunks": chunk_count,
            "message": f"文件 {file.filename} 已保存，{chunk_count} 个分片已入库",
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"上传文件失败 | filename={file.filename}: {e}")
        raise HTTPException(status_code=500, detail=f"上传失败：{e}")


@router.get("/api/files")
async def list_files() -> dict:
    """获取已上传文件列表"""
    settings = get_settings()
    upload_dir = Path(settings.file.upload_dir)

    if not upload_dir.exists():
        return {"files": []}

    files = []
    for entry in upload_dir.iterdir():
        if entry.is_file():
            stat = entry.stat()
            ext = entry.suffix.lstrip(".").lower()
            if ext not in settings.file.allowed_extensions:
                continue
            files.append({
                "filename": entry.name,
                "size": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "extension": ext,
            })

    files.sort(key=lambda f: f["modified_at"], reverse=True)
    return {"files": files}


@router.delete("/api/file/{filename}")
async def delete_file(request: Request, filename: str) -> dict:
    """删除已上传的文件及其向量数据"""
    container = request.app.state.container
    settings = get_settings()

    try:
        upload_dir = Path(settings.file.upload_dir)
        file_path = upload_dir / filename

        # 防止目录穿越
        resolved = file_path.resolve()
        if not str(resolved).startswith(str(upload_dir.resolve())):
            raise HTTPException(status_code=400, detail="非法的文件路径")

        if not file_path.exists() or not file_path.is_file():
            raise HTTPException(status_code=404, detail=f"文件 {filename} 不存在")

        deleted_vectors = 0
        # 从 Milvus 删除向量数据（仅在连接成功时）
        store = request.app.state.container.__dict__.get("milvus_store")
        if store is not None:
            try:
                deleted_vectors = store.delete_by_source(str(resolved))
            except Exception as exc:
                logger.warning(f"清理向量数据失败 | filename={filename}: {exc}")

        file_path.unlink()
        logger.info(f"文件已删除 | filename={filename}, vectors={deleted_vectors}")

        return {
            "status": "ok",
            "filename": filename,
            "deleted_vectors": deleted_vectors,
            "message": f"文件 {filename} 已删除",
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"删除文件失败 | filename={filename}: {e}")
        raise HTTPException(status_code=500, detail=f"删除失败：{e}")
