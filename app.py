import streamlit as st
import cv2
import os
import tempfile
from pathlib import Path
import time

# --- 工具函数 ---

def save_uploaded_file(uploaded_file):
    """保存上传文件到临时路径"""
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
                
                # 重置时间状态
                st.session_state.start_time = 0.0
                st.session_state.end_time = 0.0 # 0.0 表示尚未初始化
                st.session_state.duration = 0.0
                
        except Exception as e:
            st.error(f"处理上传文件时出错: {e}")
            return None
            
    return st.session_state.temp_video_path

def get_video_info(video_path):
    """获取视频元数据"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    cap.release()
    return {"fps": fps, "total_frames": total_frames, "duration": duration}

def get_frame_at_time(video_path, time_sec):
    """获取指定时间点的帧图像"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    # 跳转到指定时间
    cap.set(cv2.CAP_PROP_POS_MSEC, time_sec * 1000)
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return None

def adjust_time(key, delta, min_val, max_val):
    """辅助函数：调整 session_state 中的时间"""
    new_val = st.session_state[key] + delta
    if new_val < min_val: new_val = min_val
    if new_val > max_val: new_val = max_val
    st.session_state[key] = new_val

def extract_frames(video_path, output_dir, mode, interval, img_format, prefix, 
                   start_time, end_time, progress_bar, status_text):
    """执行抽帧任务"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    start_ms = start_time * 1000
    end_ms = end_time * 1000
    cap.set(cv2.CAP_PROP_POS_MSEC, start_ms)
    
    # 估算帧数
    clip_duration = end_time - start_time
    # 避免极短时间导致除零
    if clip_duration <= 0: clip_duration = 0.1 
    
    expected_frames_in_clip = int(clip_duration * fps)

    # 计算跳帧步长
    frame_step = 1
    if mode == "按帧间隔 (Frame Interval)":
        frame_step = int(interval)
    elif mode == "按时间间隔 (Seconds)":
        frame_step = int(interval * fps)
    if frame_step < 1: frame_step = 1

    extracted_count = 0
    processed_frames = 0
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        current_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if current_ms > end_ms:
            break
            
        if processed_frames % frame_step == 0:
            frame_name = f"{prefix}_{extracted_count:06d}.{img_format}"
            out_path = os.path.join(output_dir, frame_name)
            cv2.imwrite(out_path, frame)
            
            # 更新状态
            status_text.text(f"已保存: {frame_name}")
            extracted_count += 1

        processed_frames += 1
        
        # 进度条
        if expected_frames_in_clip > 0:
            prog = min(processed_frames / expected_frames_in_clip, 1.0)
            progress_bar.progress(prog)

    cap.release()
    return extracted_count

# --- 主程序 ---

def main():
    st.set_page_config(page_title="YOLO视频数据集助手", page_icon="✂️", layout="wide")
    st.title("✂️ YOLO 视频数据集助手")

    # 初始化 session state
    if 'start_time' not in st.session_state: st.session_state.start_time = 0.0
    if 'end_time' not in st.session_state: st.session_state.end_time = 0.0
    
    # --- 侧边栏设置 ---
    with st.sidebar:
        st.header("⚙️ 参数设置")
        output_root = st.text_input("输出根目录", value="output_frames")
        prefix = st.text_input("类别前缀 (Class)", value="fire")
        img_format = st.selectbox("格式", ["jpg", "png"])
        st.divider()
        mode = st.radio("抽样模式", ["按帧间隔 (Frame Interval)", "按时间间隔 (Seconds)"])
        if mode == "按帧间隔 (Frame Interval)":
            interval = st.number_input("间隔 (帧)", min_value=1, value=10)
        else:
            interval = st.number_input("间隔 (秒)", min_value=0.1, value=1.0)

    # --- 主界面 ---
    uploaded_video = st.file_uploader("📂 上传视频", type=['mp4', 'avi', 'mov', 'mkv'])

    if uploaded_video is not None:
        temp_path = save_uploaded_file(uploaded_video)
        
        if temp_path:
            info = get_video_info(temp_path)
            if info:
                duration = info['duration']
                fps = info['fps']
                
                # 初始化 end_time (仅第一次)
                if st.session_state.end_time == 0.0 and st.session_state.start_time == 0.0:
                    st.session_state.end_time = duration
                    st.session_state.duration = duration

                st.markdown(f"**视频时长**: `{duration:.2f}s` | **FPS**: `{fps:.2f}`")
                st.divider()

                # --- 剪辑核心区域 ---
                st.subheader("🎞️ 剪辑与预览")
                
                col_start, col_mid, col_end = st.columns([1, 0.2, 1])

                # 左侧：起始点控制
                with col_start:
                    st.markdown("#### ▶️ 起始点 (Start)")
                    
                    # 预览图
                    start_img = get_frame_at_time(temp_path, st.session_state.start_time)
                    if start_img is not None:
                        st.image(start_img, use_container_width=True)
                    else:
                        st.warning("无法获取预览")

                    # 滑块
                    st.slider(
                        "调整起始时间", 0.0, duration, key="start_time", 
                        label_visibility="collapsed"
                    )
                    
                    # 微调按钮组
                    c1, c2, c3, c4 = st.columns(4)
                    c1.button("⏪ -1s", key="s_m1", on_click=adjust_time, args=('start_time', -1.0, 0, duration))
                    c2.button("◀️ -0.1s", key="s_m01", on_click=adjust_time, args=('start_time', -0.1, 0, duration))
                    c3.button("▶️ +0.1s", key="s_p01", on_click=adjust_time, args=('start_time', 0.1, 0, duration))
                    c4.button("⏩ +1s", key="s_p1", on_click=adjust_time, args=('start_time', 1.0, 0, duration))
                    
                    st.info(f"当前起始: **{st.session_state.start_time:.2f} s**")

                # 右侧：结束点控制
                with col_end:
                    st.markdown("#### ⏹️ 结束点 (End)")
                    
                    # 预览图
                    end_img = get_frame_at_time(temp_path, st.session_state.end_time)
                    if end_img is not None:
                        st.image(end_img, use_container_width=True)
                    else:
                        st.warning("无法获取预览")

                    # 滑块
                    st.slider(
                        "调整结束时间", 0.0, duration, key="end_time", 
                        label_visibility="collapsed"
                    )

                    # 微调按钮组
                    c1, c2, c3, c4 = st.columns(4)
                    c1.button("⏪ -1s", key="e_m1", on_click=adjust_time, args=('end_time', -1.0, 0, duration))
                    c2.button("◀️ -0.1s", key="e_m01", on_click=adjust_time, args=('end_time', -0.1, 0, duration))
                    c3.button("▶️ +0.1s", key="e_p01", on_click=adjust_time, args=('end_time', 0.1, 0, duration))
                    c4.button("⏩ +1s", key="e_p1", on_click=adjust_time, args=('end_time', 1.0, 0, duration))

                    st.info(f"当前结束: **{st.session_state.end_time:.2f} s**")

                st.divider()

                # --- 底部：执行栏 ---
                final_duration = st.session_state.end_time - st.session_state.start_time
                
                # 校验
                valid_range = True
                if final_duration <= 0:
                    st.error("⚠️ 结束时间必须大于起始时间！")
                    valid_range = False
                
                btn_col, info_col = st.columns([1, 3])
                
                with btn_col:
                    start_btn = st.button("🚀 开始提取图片", type="primary", disabled=not valid_range, use_container_width=True)
                
                with info_col:
                    if valid_range:
                        st.write(f"即将处理时长: **{final_duration:.2f}s** | 预计输出目录: `{os.path.join(output_root, prefix)}`")

                if start_btn and valid_range:
                    final_output_dir = os.path.join(output_root, prefix)
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    s_time = time.time()
                    try:
                        count = extract_frames(
                            temp_path, final_output_dir, mode, interval, img_format, prefix,
                            st.session_state.start_time, st.session_state.end_time,
                            progress_bar, status_text
                        )
                        st.success(f"✅ 完成！共生成 {count} 张图片，耗时 {time.time() - s_time:.2f}s")
                        st.balloons()
                    except Exception as e:
                        st.error(f"出错: {e}")

if __name__ == "__main__":
    main()
