import streamlit as st
import cv2
import os
import tempfile
from pathlib import Path
import time

def save_uploaded_file(uploaded_file):
    """
    将上传的文件保存到临时文件，以便 OpenCV 读取。
    返回临时文件路径。
    """
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
            tmp_file.write(uploaded_file.read())
            return tmp_file.name
    except Exception as e:
        st.error(f"处理上传文件时出错: {e}")
        return None

def extract_frames(video_path, output_dir, mode, interval, img_format, prefix, progress_bar, status_text, image_placeholder):
    """
    核心抽帧逻辑
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        st.error("无法打开视频文件。")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    st.info(f"视频加载成功: FPS={fps:.2f}, 总帧数={total_frames}")

    # 计算跳帧数
    frame_step = 1
    if mode == "按帧间隔 (Frame Interval)":
        frame_step = int(interval)
    elif mode == "按时间间隔 (Seconds)":
        frame_step = int(interval * fps)
    
    if frame_step < 1:
        frame_step = 1

    extracted_count = 0
    saved_count = 0
    
    # 确保输出目录存在
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 仅当当前帧符合间隔要求时保存
        if extracted_count % frame_step == 0:
            frame_name = f"{prefix}_{saved_count:06d}.{img_format}"
            out_path = os.path.join(output_dir, frame_name)
            
            cv2.imwrite(out_path, frame)
            saved_count += 1
            
            # 更新UI (为了性能，不必每一帧都刷新，但这里每抽一帧刷新一次作为反馈)
            status_text.text(f"正在提取: {saved_count} 帧 ({extracted_count}/{total_frames})")
            
            # 显示预览 (每保存10张图更新一次预览，避免UI太卡)
            if saved_count % 1 == 0: 
                # OpenCV是BGR，Streamlit需RGB
                preview_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image_placeholder.image(preview_frame, caption=f"最近提取: {frame_name}", channels="RGB")

        extracted_count += 1
        
        # 更新进度条
        progress = min(extracted_count / total_frames, 1.0)
        progress_bar.progress(progress)

    cap.release()
    return saved_count

def main():
    st.set_page_config(page_title="视频抽帧工具", page_icon="🎬", layout="wide")
    
    st.title("🎬 YOLO 视频抽帧助手")
    st.markdown("""
    本工具用于从视频中快速提取关键帧，生成的图片可直接用于 **YOLO** 等目标检测模型的标注和训练。
    """)

    # 侧边栏配置
    st.sidebar.header("⚙️ 参数配置")
    
    output_root = st.sidebar.text_input("输出根目录", value="output_frames")
    
    prefix = st.sidebar.text_input("文件名前缀 (Label)", value="frame", help="通常填写类别名，如 'car', 'person' 等")
    
    mode = st.sidebar.radio("抽样模式", ["按帧间隔 (Frame Interval)", "按时间间隔 (Seconds)"])
    
    if mode == "按帧间隔 (Frame Interval)":
        interval = st.sidebar.number_input("每隔多少帧提取一张", min_value=1, value=10, step=1)
    else:
        interval = st.sidebar.number_input("每隔多少秒提取一张", min_value=0.1, value=1.0, step=0.1)
        
    img_format = st.sidebar.selectbox("图片格式", ["jpg", "png"], index=0)

    # 主区域
    uploaded_video = st.file_uploader("请上传视频文件 (mp4, avi, mov, mkv)", type=['mp4', 'avi', 'mov', 'mkv'])

    if uploaded_video is not None:
        # 显示视频信息概要
        st.divider()
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.video(uploaded_video)
        
        with col2:
            st.write("### 准备就绪")
            st.write(f"**文件名:** {uploaded_video.name}")
            st.write(f"**输出路径:** `{os.path.abspath(os.path.join(output_root, prefix))}`")
            
            start_btn = st.button("🚀 开始提取", type="primary")

        if start_btn:
            # 创建特定子目录，避免文件混杂
            final_output_dir = os.path.join(output_root, prefix)
            
            # 临时保存视频
            temp_path = save_uploaded_file(uploaded_video)
            
            if temp_path:
                progress_bar = st.progress(0)
                status_text = st.empty()
                image_placeholder = st.empty()

                start_time = time.time()
                
                try:
                    count = extract_frames(
                        temp_path, 
                        final_output_dir, 
                        mode, 
                        interval, 
                        img_format, 
                        prefix,
                        progress_bar,
                        status_text,
                        image_placeholder
                    )
                    
                    elapsed = time.time() - start_time
                    st.success(f"✅ 提取完成！共保存 **{count}** 张图片。耗时: {elapsed:.2f}秒")
                    st.balloons()
                    st.info(f"图片已保存在: {os.path.abspath(final_output_dir)}")
                    
                finally:
                    # 清理临时文件
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

if __name__ == "__main__":
    main()
