import os
import re
import fitz  # PyMuPDF
from langchain.schema import Document

class PDFKnowledgeBuilder:
    """
    专业的PDF知识库构建器
    """
    def __init__(self):
        # 简化：不需要loaders字典，直接使用PyMuPDF
        pass
    
    def build_from_pdf(self, pdf_path, output_dir="./knowledge"):
        """
        从PDF构建知识库，保留丰富结构
        """
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. 使用专业PDF解析器提取内容
        documents = self._extract_with_structure(pdf_path)
        
        # 2. 添加元数据
        enriched_docs = self._enrich_metadata(documents, pdf_path)
        
        # 3. 智能切分（保留章节结构）
        chunks = self._smart_chunking(enriched_docs)
        
        # 4. 保存为txt（保留结构信息）
        self._save_with_structure(chunks, output_dir)
        
        print(f"✅ 成功处理 {pdf_path}")
        print(f"   生成了 {len(chunks)} 个文本文件")
        
        return chunks
    
    def _extract_with_structure(self, pdf_path):
        """
        使用PyMuPDF提取PDF，保留结构信息
        """
        doc = fitz.open(pdf_path)
        documents = []
        
        for page_num, page in enumerate(doc):
            # 提取文本块（保留位置信息）
            blocks = page.get_text("dict")
            
            for block in blocks["blocks"]:
                if "lines" in block:
                    for line in block["lines"]:
                        if line["spans"]:
                            text = " ".join([span["text"] for span in line["spans"]])
                            font_size = line["spans"][0]["size"] if line["spans"] else 12
                            
                            # 根据字体大小判断标题层级
                            if font_size > 14:
                                text = f"# {text}"  # 一级标题
                            elif font_size > 12:
                                text = f"## {text}"  # 二级标题
                            
                            documents.append({
                                "text": text.strip(),
                                "page": page_num,
                                "font_size": font_size,
                                "bbox": block["bbox"]  # 位置信息
                            })
        
        doc.close()
        return documents
    
    def _enrich_metadata(self, documents, pdf_path):
        """
        丰富元数据
        """
        for doc in documents:
            doc["metadata"] = {
                "source": os.path.basename(pdf_path),
                "source_type": "pdf",
                "page": doc.get("page", 0),
                "section_level": self._detect_section_level(doc["text"]),
                "has_table": self._detect_table(doc["text"]),
                "has_image": self._detect_image(doc.get("bbox", None))
            }
        
        return documents
    
    def _detect_section_level(self, text):
        """
        检测文本的章节层级
        """
        # 根据Markdown标记判断
        if text.startswith("# "):
            return 1
        elif text.startswith("## "):
            return 2
        elif text.startswith("### "):
            return 3
        
        # 根据数字编号判断
        if re.match(r'^\d+\.\d+\.\d+', text):
            return 3
        elif re.match(r'^\d+\.\d+', text):
            return 2
        elif re.match(r'^\d+\.', text):
            return 1
        
        return 0  # 正文
    
    def _detect_table(self, text):
        """
        检测文本是否包含表格
        """
        # 检测Markdown表格
        if '|' in text and '---' in text:
            return True
        
        # 检测是否有多个空格分隔的列
        lines = text.split('\n')
        table_rows = 0
        for line in lines:
            # 检查是否有3个以上的连续空格分隔的内容
            if re.search(r'\S+\s{2,}\S+\s{2,}\S+', line):
                table_rows += 1
        
        return table_rows >= 3
    
    def _detect_image(self, bbox):
        """
        检测是否有图片
        """
        if bbox:
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            # 如果区域较大，可能是图片占位
            if width > 100 and height > 100:
                return True
        return False
    
    def _smart_chunking(self, documents):
        """
        智能切分，保留文档结构
        """
        chunks = []
        current_chunk = []
        current_section = None
        current_metadata = None
        
        for doc in documents:
            text = doc["text"]
            
            # 过滤空文本
            if not text.strip():
                continue
            
            # 检测新章节开始（以#开头）
            if text.startswith("#") and len(current_chunk) > 0:
                # 保存当前章节
                if current_chunk:
                    chunks.append({
                        "content": "\n".join(current_chunk),
                        "section": current_section,
                        "metadata": current_metadata
                    })
                current_chunk = [text]
                current_section = text
                current_metadata = doc["metadata"]
            else:
                current_chunk.append(text)
                if not current_section:
                    current_section = "Introduction"
                    current_metadata = doc["metadata"]
            
            # 控制chunk大小不超过800字符
            current_length = len("\n".join(current_chunk))
            if current_length > 800:
                chunks.append({
                    "content": "\n".join(current_chunk),
                    "section": current_section,
                    "metadata": current_metadata
                })
                current_chunk = []
                current_section = None
        
        # 保存最后一个chunk
        if current_chunk:
            chunks.append({
                "content": "\n".join(current_chunk),
                "section": current_section,
                "metadata": current_metadata
            })
        
        return chunks
    
    def _save_with_structure(self, chunks, output_dir):
        """
        保存时保留结构信息
        """
        for i, chunk in enumerate(chunks):
            # 生成安全的文件名
            if chunk["section"]:
                section_name = chunk["section"].replace("#", "").strip()
                section_name = re.sub(r'[<>:"/\\|?*]', '_', section_name)  # 移除非法字符
                section_name = section_name[:50]  # 限制长度
            else:
                section_name = f"chunk_{i}"
            
            filename = f"{output_dir}/{section_name}_{i}.txt"
            
            with open(filename, "w", encoding="utf-8") as f:
                # 写入元数据头部
                f.write(f"# SOURCE: {chunk['metadata']['source']}\n")
                f.write(f"# PAGE: {chunk['metadata']['page']}\n")
                f.write(f"# SECTION: {chunk['section']}\n")
                f.write(f"# TYPE: {chunk['metadata'].get('source_type', 'pdf')}\n\n")
                
                # 写入内容
                f.write(chunk["content"])
        
        print(f"   文件保存到: {output_dir}")


# 使用示例
if __name__ == "__main__":
    # 创建构建器
    builder = PDFKnowledgeBuilder()
    
    # 处理PDF文件
    pdf_file = "./knowledge/G24_Guidelines_on_Implementation_of_ATS.pdf"
    
    if os.path.exists(pdf_file):
        chunks = builder.build_from_pdf(pdf_file, output_dir="./knowledge")
        
        # 打印前3个chunk的信息
        print("\n📄 生成的文档摘要:")
        for i, chunk in enumerate(chunks[:3]):
            print(f"\n--- Chunk {i+1} ---")
            print(f"章节: {chunk['section']}")
            print(f"内容预览: {chunk['content'][:100]}...")
    else:
        print(f"文件不存在: {pdf_file}")
        print("请确保PDF文件路径正确")