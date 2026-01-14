# checkpoints
## 记录时间 2026/1/14 10:19
### 当前任务
借鉴已有代码，实现flux制备参数推荐。

全链路环节：抽取->推荐。

已有代码逻辑：
- 核心是混合排序（fusion_rank）机制：
  ```python
    # 1. 向量召回与排序：计算query_embedding和每条record的embedding（来自`目的`）的余弦相似度，返回按相似度排序的top_k条记录
    pool = vector_rank(records, query_embedding, top_k=pool_size)

    # 2. hard字段过滤：根据用户意图中的产物过滤，只保留符合用户意图的记录
    # NOTE：如要扩展换材料，这个字段需要修改
    product_name = (intent_filters.get("hard") or {}).get("产物") or intent_filters.get("hard", {}).get("product")
    pool = filter_by_product(pool, product_name)

    # 3. soft字段过滤：根据用户意图中的数值和文本，计算score。大概逻辑是：如果在用户意图值里，则+score。
    numerical_filters = intent_filters.get("soft_numerical") or {}
    text_filters = intent_filters.get("soft_text") or {}

    rescored: List[Tuple[Record, float]] = []
    for rec, base_sim in pool:
        final_score = score_record(rec, base_sim, numerical_filters, text_filters) 
        # NOTE: 重点在于编写代码、人工规则的手动过滤。因为：base_sim 是余弦相似度（-1.0~1.0），score 都是整数整数的加。
        rescored.append((rec, final_score))
    rescored.sort(key=lambda item: item[1], reverse=True)
    return rescored[:top_k]
    ```

1. 准备数据：
   1. 确认好抽取记录里的`目的`字段，确认好用户`query`，确认好要推荐的内容
      1. 【可变】抽取记录里的`目的`字段：[记录示例](data/extract_result/obj_flux_9.json)里的`objective`
      2. 【可变】用户`query`示例："利用机械合金化预制体与助熔剂法，快速生长成分可控、高质量且大尺寸的 BaFe2(As1−xPx)2 系列单晶。"
      3. 【可变】要推荐的内容：[推荐示例](flux数据抽取测试集.csv)里的表头就是要推荐的内容，第一行是对其按字段的解释。也直接放在下面了：
            ```csv
            目标产物,生长方法,原料,原料处理,原料摩尔比,助熔剂信息,籽晶,容器,升温到次高温时间,次高温段温度,次高温段保温时间,升温到最高温时间,最高温段保温温度,最高温段保温时间,降温速率,降温时间,低温段保温温度,低温段保温时间,冷却速率,分离方式,分离温度,晶体的进一步处理,产物晶体的信息
            目标生长的晶体材料化学式,晶体的具体生长方法,用于晶体生长的原材料,在Flux方法进行前对原料的处理方法,目标晶体组分原料的摩尔比例,所选用的助熔剂（溶剂）的化学式和比例,是否加入籽晶，辅助晶体生长,装填原料的容器,达到次高温度所花费的时间,升到最高温前的次高温度,次高温段的保温时间,达到升温温度所花费的总时间。,助熔剂溶液在生长过程中的高温段保温温度,在高温段保温温度持续的时间,高温段保温结束后开始降温后的降温速率,高温段保温结束后降温所用时间,降温后在低温段保温的温度,降温后在低温段保温的时间,低温段保温结束后的冷却速率,将生长的晶体从固化的助熔剂中分离出来的方法。,将生长的晶体从固化的助熔剂中分离出来的温度。,对分离出来的晶体的进一步处理的方式,对最终产物的信息描述
            ```
   2. （待确定，也可能不需要）需要一个代码文件，从抽取的结构体转换为用于推荐的json格式（就是从多层的json变为一层的？）
   3. 需要提前准备好`database_ready_for_rag`，对抽取里的`目的`字段做好embed
2. 推荐流程：
   1. Phase 1: 解析用户意图
      1. 意图解析json需要修改
   2. Phase 2: 生成向量召回 embedding（可直接复用）
   3. Phase 2: 混合检索+融合排序
      1. 用意图做过滤，需要修改
   4. Phase 3: 统计画像 & 溯源证据
      1. 选择什么作为evidence提供给LLM做推荐，需要修改
   5. Phase 4: 调用推理 LLM 生成最终回复
      1. build_reasoning_prompt，需要修改
         1. evidence做好和第4点的适配
         2. 需要推荐的内容

### 遐想未来任务（非当前实现）
1. 设计一个“meta-推荐智能体”，输入“抽取记录里的`目的`字段、用户`query`、要推荐的内容”（【可变】内容），输出一个实现完整推荐流程的智能体
   1. 需求痛点：输入总是在变的，每变下都需要改代码
   2. 设计“meta-推荐智能体”，自动写prompt，修改要修改的地方