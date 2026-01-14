import streamlit as st
import cv2
import os
import tempfile
from pathlib import Path
import time

# --- 工具函数 ---

def save_uploaded_file(uploaded_file):
    """保存上传文件到临时路径并缓存"""
    if 'current_file_id' not in st.session_state or st.session_state.current_file_id != uploaded_file.file_id:
        if 'temp_video_path' in st.session_state and os.path.exists(st.session_state.temp_video_path):
            try:
                os.remove(st.session_state.temp_video_path)
            except:
                pass

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                tmp_file.write(uploaded_file.read())
                st.session_state.temp_video_path = tmp_file.name
                st.session_state.current_file_id = uploaded_file.file_id
                
                # 重置状态
                st.session_state.start_time = 0.0
                st.session_state.end_time = 0.0 
                st.session_state.duration = 0.0
        except Exception as e:
            st.error(f"文件处理失败: {e}")
            return None
            
    return st.session_state.temp_video_path

def get_video_info(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    cap.release()
    return {"fps": fps, "total_frames": total_frames, "duration": duration}

def get_frame_at_time(video_path, time_sec):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, time_sec * 1000)
    ret, frame = cap.read()
    cap.release()
    if ret:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return None

def adjust_time(key, delta, max_val):
    new_val = st.session_state[key] + delta
    st.session_state[key] = max(0.0, min(new_val, max_val))

# --- 核心任务 ---

def extract_frames(video_path, output_dir, mode, interval, img_format, prefix, 
                   start_time, end_time, progress_bar, status_text):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)
    
    end_ms = end_time * 1000
    expected_frames = int((end_time - start_time) * fps)
    
    frame_step = int(interval) if mode == "按帧间隔 (Frame Interval)" else int(interval * fps)
    frame_step = max(1, frame_step)

    extracted_count = 0
    processed_frames = 0
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    while True:
        ret, frame = cap.read()
        if not ret or cap.get(cv2.CAP_PROP_POS_MSEC) > end_ms:
            break
            
        if processed_frames % frame_step == 0:
            frame_name = f"{prefix}_{extracted_count:06d}.{img_format}"
            cv2.imwrite(os.path.join(output_dir, frame_name), frame)
            status_text.text(f"已生成: {frame_name}")
            extracted_count += 1

        processed_frames += 1
        if expected_frames > 0:
            progress_bar.progress(min(processed_frames / expected_frames, 1.0))

    cap.release()
    return extracted_count

# --- UI 界面 ---

def main():
    st.set_page_config(page_title="YOLO 视频预处理工具", page_icon="🎬", layout="wide")
    st.title("🎬 YOLO 视频抽帧预处理工具")

    if 'start_time' not in st.session_state: st.session_state.start_time = 0.0
    if 'end_time' not in st.session_state: st.session_state.end_time = 0.0

    # 1. 侧边栏配置
    with st.sidebar:
        st.header("⚙️ 全局配置")
        output_root = st.text_input("输出目录", value="data_frames")
        prefix = st.text_input("类别名", value="object")
        img_format = st.selectbox("图片格式", ["jpg", "png"])
        st.divider()
        st.header("⏱️ 抽帧策略")
        mode = st.radio("模式", ["按帧间隔", "按秒间隔"])
        if mode == "按帧间隔":
            interval = st.number_input("间隔帧数", min_value=1, value=15)
        else:
            interval = st.number_input("间隔秒数", min_value=0.1, value=1.0, step=0.1)

    # 2. 文件上传
    uploaded_video = st.file_uploader("第一步：上传原始视频", type=['mp4', 'avi', 'mov', 'mkv'])

    if uploaded_video:
        temp_path = save_uploaded_file(uploaded_video)
        info = get_video_info(temp_path)
        
        if info:
            duration = info['duration']
            if st.session_state.end_time == 0.0: st.session_state.end_time = duration

            # --- 新增功能：视频预览区 ---
            st.subheader("📺 第二步：预览并记录时间点")
            with st.expander("点击展开/折叠原始视频播放器", expanded=True):
                st.video(uploaded_video)
                st.caption("💡 提示：请先观看视频，记录下目标物体出现的【起始时间】和【结束时间】，然后在下方进行精确剪裁。")

            st.divider()

            # --- 剪裁预览区 ---
            st.subheader("✂️ 第三步：精确剪裁预览")
            col_s, _, col_e = st.columns([1, 0.1, 1])

            # 起始预览
            with col_s:
                st.markdown("**▶️ 起始帧预览**")
                s_frame = get_frame_at_time(temp_path, st.session_state.start_time)
                if s_frame is not None: st.image(s_frame, use_container_width=True)
                
                st.slider("起始秒数", 0.0, duration, key="start_time")
                c1, c2, c3, c4 = st.columns(4)
                c1.button("⏪ -1s", key="sm1", on_click=adjust_time, args=('start_time', -1.0, duration))
                c2.button("◀️ -0.1s", key="sm01", on_click=adjust_time, args=('start_time', -0.1, duration))
                c3.button("▶️ +0.1s", key="sp01", on_click=adjust_time, args=('start_time', 0.1, duration))
                c4.button("⏩ +1s", key="sp1", on_click=adjust_time, args=('start_time', 1.0, duration))

            # 结束预览
            with col_e:
                st.markdown("**⏹️ 结束帧预览**")
                e_frame = get_frame_at_time(temp_path, st.session_state.end_time)
                if e_frame is not None: st.image(e_frame, use_container_width=True)
                
                st.slider("结束秒数", 0.0, duration, key="end_time")
                c1, c2, c3, c4 = st.columns(4)
                c1.button("⏪ -1s", key="em1", on_click=adjust_time, args=('end_time', -1.0, duration))
                c2.button("◀️ -0.1s", key="em01", on_click=adjust_time, args=('end_time', -0.1, duration))
                c3.button("▶️ +0.1s", key="ep01", on_click=adjust_time, args=('end_time', 0.1, duration))
                c4.button("⏩ +1s", key="ep1", on_click=adjust_time, args=('end_time', 1.0, duration))

            st.divider()

            # --- 执行区 ---
            valid = st.session_state.end_time > st.session_state.start_time
            if not valid: st.error("错误：结束时间必须大于起始时间")
            
            if st.button("🚀 开始批量抽帧", type="primary", disabled=not valid, use_container_width=True):
                out_dir = os.path.join(output_root, prefix)
                prog = st.progress(0)
                status = st.empty()
                
                start_proc = time.time()
                count = extract_frames(temp_path, out_dir, mode, interval, img_format, prefix, 
                                       st.session_state.start_time, st.session_state.end_time, prog, status)
                
                st.success(f"处理完成！提取了 {count} 张图片。耗时: {time.time()-start_proc:.2f}s")
                st.info(f"保存路径: {os.path.abspath(out_dir)}")
                st.balloons()

if __name__ == "__main__":
    main()