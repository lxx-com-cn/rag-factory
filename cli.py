#!/usr/bin/env python3
import os
import sys
import argparse
import logging
import asyncio
from pathlib import Path

# 强制离线模式
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.utils.logger import setup_logging
from src.commands.embed_command import EmbedCommand
from src.commands.chat_command import ChatCommand
from src.commands.validate_command import ValidateCommand
from src.commands.evaluate_command import EvaluateCommand
from src.commands.collections_command import CollectionsCommand


def setup_async_event_loop():
    """设置异步事件循环（Windows兼容性）"""
    try:
        if sys.platform == 'win32':
            asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop
    except Exception as e:
        print(f"事件循环设置失败: {e}")
        return asyncio.get_event_loop()


async def async_main():
    """异步主函数"""
    parser = argparse.ArgumentParser(description="RAG-Factory: 优化版RAG系统")
    subparsers = parser.add_subparsers(dest="command", help="可用命令", required=True)

    # collections 命令
    collections_parser = subparsers.add_parser("collections", help="Milvus集合管理")
    collections_parser.add_argument("--action", type=str, required=True,
                                   choices=["list", "delete", "info", "stats"],
                                   help="操作类型")
    collections_parser.add_argument("--milvus_host", type=str, default="localhost", help="Milvus主机")
    collections_parser.add_argument("--milvus_port", type=int, default=19530, help="Milvus端口")
    collections_parser.add_argument("--collection_name", type=str, help="集合名称")

    # embed 命令
    embed_parser = subparsers.add_parser("embed", help="文档嵌入处理（异步+缓存+混合检索）")
    embed_parser.add_argument("--knowledge_dir", type=str, required=True, help="知识库目录路径")
    embed_parser.add_argument("--domain", type=str, required=True, choices=["medical", "legal", "finance", "general"],
                              help="知识领域")

    # 分块参数组
    chunk_group = embed_parser.add_argument_group("分块参数")
    chunk_group.add_argument("--chunk_strategy", type=str, default="dynamic",
                             choices=["fixed", "semantic", "dynamic", "advanced"],
                             help="分块策略")
    chunk_group.add_argument("--target_chunk_size", type=int, default=500, help="目标分块大小")
    chunk_group.add_argument("--chunk_overlap", type=int, default=50, help="分块重叠大小")
    chunk_group.add_argument("--min_chunk_size", type=int, default=100, help="最小分块大小")
    chunk_group.add_argument("--max_chunk_size", type=int, default=1000, help="最大分块大小")
    chunk_group.add_argument("--semantic_threshold", type=float, default=0.7, help="语义相似度阈值")
    chunk_group.add_argument("--enable_window_compression", action="store_true", help="启用窗口压缩")

    # 模型参数组
    model_group = embed_parser.add_argument_group("模型参数")
    model_group.add_argument("--embedding_model", type=str,
                             default="/home/yaoxp/models/Qwen3-Embedding-06B/",
                             help="嵌入模型路径")
    model_group.add_argument("--rerank_model", type=str, help="重排序模型路径")
    model_group.add_argument("--vector_db", type=str, default="milvus",
                             choices=["milvus"], help="向量数据库类型")
    model_group.add_argument("--output_dir", type=str, default="output/embeddings", help="输出目录")
    model_group.add_argument("--milvus_collection", type=str, help="指定Milvus集合名称")
    model_group.add_argument("--clear_collection", action="store_true", help="嵌入前清空集合")

    # Milvus配置参数组
    milvus_group = embed_parser.add_argument_group("Milvus配置")
    milvus_group.add_argument("--milvus_host", type=str, default="localhost", help="Milvus主机地址")
    milvus_group.add_argument("--milvus_port", type=int, default=19530, help="Milvus端口")

    # 优化参数组
    optimization_group = embed_parser.add_argument_group("优化参数")
    optimization_group.add_argument("--max_workers", type=int, default=4, help="最大工作线程数")
    optimization_group.add_argument("--batch_size", type=int, default=32, help="批处理大小")
    optimization_group.add_argument("--enable_cache", action="store_true", help="启用缓存")
    optimization_group.add_argument("--enable_bm25", action="store_true", help="启用BM25稀疏检索")

    # chat 命令
    chat_parser = subparsers.add_parser("chat", help="RAG对话")
    chat_parser.add_argument("--model", type=str, required=True, help="LLM模型路径")
    chat_parser.add_argument("--adapter", type=str, help="微调适配器路径")
    chat_parser.add_argument("--domain", type=str, required=True, help="查询领域")
    chat_parser.add_argument("--knowledge_base", type=str, help="指定知识库")

    # 检索参数组
    retrieval_group = chat_parser.add_argument_group("检索参数")
    retrieval_group.add_argument("--top_k", type=int, default=5, help="检索数量")
    retrieval_group.add_argument("--rerank_model", type=str, help="重排序模型路径")
    retrieval_group.add_argument("--expansion_strategy", type=str,
                                 choices=["keyword", "semantic", "hybrid"],
                                 help="查询扩展策略")
    retrieval_group.add_argument("--similarity_threshold", type=float, default=0.7,
                                 help="相似度阈值")
    retrieval_group.add_argument("--stream", action="store_true", help="流式输出")

    # 模型参数组
    chat_model_group = chat_parser.add_argument_group("模型参数")
    chat_model_group.add_argument("--embedding_model", type=str,
                                  default="/home/yaoxp/models/Qwen3-Embedding-06B/",
                                  help="嵌入模型路径")

    # Milvus配置参数组
    chat_milvus_group = chat_parser.add_argument_group("Milvus配置")
    chat_milvus_group.add_argument("--milvus_host", type=str, default="localhost", help="Milvus主机地址")
    chat_milvus_group.add_argument("--milvus_port", type=int, default=19530, help="Milvus端口")
    chat_milvus_group.add_argument("--milvus_collection", type=str, help="Milvus集合名称")

    chat_parser.add_argument("--session_id", type=str, help="会话ID")

    # Web UI 参数
    chat_parser.add_argument("--web_ui", action="store_true", help="启动Web UI")
    chat_parser.add_argument("--web_ui_host", type=str, default="0.0.0.0", help="Web UI主机")
    chat_parser.add_argument("--web_ui_port", type=int, default=8000, help="Web UI端口")

    # validate 命令
    validate_parser = subparsers.add_parser("validate", help="验证知识库")
    validate_parser.add_argument("--knowledge_base", type=str, required=True, help="知识库名称")
    validate_parser.add_argument("--domain", type=str, required=True, help="领域")
    validate_parser.add_argument("--test_queries", type=str, help="测试查询文件")

    # 验证参数组
    validate_group = validate_parser.add_argument_group("验证参数")
    validate_group.add_argument("--embedding_model", type=str,
                                default="/home/yaoxp/models/Qwen3-Embedding-06B/",
                                help="嵌入模型路径")
    validate_group.add_argument("--rerank_model", type=str, help="重排序模型路径")
    validate_group.add_argument("--expansion_strategy", type=str,
                                choices=["keyword", "semantic", "hybrid"],
                                help="查询扩展策略")
    validate_group.add_argument("--similarity_threshold", type=float, default=0.7,
                                help="相似度阈值")
    validate_group.add_argument("--top_k", type=int, default=5, help="检索数量")
    validate_group.add_argument("--validation_metrics", type=str, nargs="+",
                                default=["recall", "precision", "f1", "ndcg"],
                                help="验证指标")

    # Milvus配置参数组
    validate_milvus_group = validate_parser.add_argument_group("Milvus配置")
    validate_milvus_group.add_argument("--milvus_host", type=str, default="localhost", help="Milvus主机地址")
    validate_milvus_group.add_argument("--milvus_port", type=int, default=19530, help="Milvus端口")
    validate_milvus_group.add_argument("--milvus_collection", type=str, help="Milvus集合名称")

    validate_parser.add_argument("--output_dir", type=str, default="output/validation", help="输出目录")

    # evaluate 命令
    evaluate_parser = subparsers.add_parser("evaluate", help="评估RAG系统")
    evaluate_parser.add_argument("--task", type=str, required=True,
                                 choices=["retrieval", "generation", "end_to_end"], help="评估任务")
    evaluate_parser.add_argument("--dataset", type=str, required=True, help="评估数据集路径")
    evaluate_parser.add_argument("--domain", type=str, required=True, help="领域")
    evaluate_parser.add_argument("--metrics", type=str, nargs="+",
                                 default=["recall", "precision", "ndcg"], help="评估指标")

    # 模型参数组
    evaluate_model_group = evaluate_parser.add_argument_group("模型参数")
    evaluate_model_group.add_argument("--model", type=str, help="LLM模型路径")
    evaluate_model_group.add_argument("--adapter", type=str, help="微调适配器路径")
    evaluate_model_group.add_argument("--embedding_model", type=str,
                                      default="/home/yaoxp/models/Qwen3-Embedding-06B/",
                                      help="嵌入模型路径")
    evaluate_model_group.add_argument("--rerank_model", type=str, help="重排序模型路径")
    evaluate_model_group.add_argument("--expansion_strategy", type=str,
                                      choices=["keyword", "semantic", "hybrid"],
                                      help="查询扩展策略")
    evaluate_model_group.add_argument("--similarity_threshold", type=float, default=0.7,
                                      help="相似度阈值")

    # Milvus配置参数组
    evaluate_milvus_group = evaluate_parser.add_argument_group("Milvus配置")
    evaluate_milvus_group.add_argument("--milvus_host", type=str, default="localhost", help="Milvus主机地址")
    evaluate_milvus_group.add_argument("--milvus_port", type=int, default=19530, help="Milvus端口")
    evaluate_milvus_group.add_argument("--milvus_collection", type=str, help="Milvus集合名称")

    evaluate_parser.add_argument("--output_dir", type=str, default="output/evaluation", help="输出目录")

    # 通用参数
    for subparser in [collections_parser, embed_parser, chat_parser, validate_parser, evaluate_parser]:
        if subparser != collections_parser:  # collections命令不需要log_level和config
            subparser.add_argument("--log_level", type=str, default="INFO",
                                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
            subparser.add_argument("--config", type=str, help="配置文件路径")

    args = parser.parse_args()

    # 设置日志
    if hasattr(args, 'log_level'):
        setup_logging(level=args.log_level)
    logger = logging.getLogger(__name__)

    try:
        if args.command == "collections":
            logger.info("使用集合管理命令")
            command = CollectionsCommand(args)
            success = command.execute()

        elif args.command == "embed":
            logger.info("使用嵌入命令（异步处理）")
            command = EmbedCommand(args)
            success = await command.execute()

        elif args.command == "chat":
            command = ChatCommand(args)
            success = command.execute()

        elif args.command == "validate":
            logger.info("使用验证命令（异步处理）")
            command = ValidateCommand(args)
            success = await command.execute()

        elif args.command == "evaluate":
            command = EvaluateCommand(args)
            success = await command.execute()

        else:
            parser.print_help()
            return

        if not success:
            logger.error(f"{args.command} 命令执行失败")
            sys.exit(1)

    except Exception as e:
        logger.error(f"命令执行异常: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        sys.exit(1)


def main():
    """主函数"""
    loop = setup_async_event_loop()
    logger = logging.getLogger(__name__)

    try:
        if loop.is_running():
            task = loop.create_task(async_main())
            loop.run_until_complete(task)
        else:
            loop.run_until_complete(async_main())

    except KeyboardInterrupt:
        logger.info("程序被用户中断")
    except Exception as e:
        logger.error(f"程序执行异常: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        sys.exit(1)
    finally:
        if not loop.is_closed():
            loop.close()


if __name__ == "__main__":
    main()