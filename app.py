import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

# --- 페이지 설정 ---
st.set_page_config(page_title="YOLOv8 Object Detection App", layout="wide")

st.title("🔍 실시간 객체 탐지 웹 앱")
st.write("이미지를 업로드하면 YOLOv8 모델이 객체를 탐지하여 보여줍니다.")


# --- 모델 로드 (캐싱을 이용해 앱 속도 향상) ---
@st.cache_resource  # 모델을 한 번만 로드하도록 캐싱
def load_model():
    # 'yolov8n.pt'는 사각형 박스(Detection) 모델입니다.
    # 만약 세그멘테이션을 원하시면 'yolov8n-seg.pt'로 변경하세요.
    model = YOLO('yolov8n.pt')
    return model


model = load_model()

# --- 사이드바: 설정 ---
st.sidebar.header("🔧 모델 설정")
# 신뢰도 임계값 (Confidence Threshold) 조절 슬라이더
conf_score = st.sidebar.slider("신뢰도 임계값 (Confidence)", 0.0, 1.0, 0.4, 0.05)

# --- 메인 화면: 이미지 업로드 ---
uploaded_file = st.file_uploader("이미지 파일을 선택하세요...", type=["jpg", "jpeg", "png"])

# --- 결과 출력 로직 ---
if uploaded_file is not None:
    # 1. 업로드된 이미지를 PIL 이미지로 변환 후 RGB로 강제 변환 (4채널 방지)
    image = Image.open(uploaded_file).convert("RGB")

    # 웹 화면을 두 칸으로 나눕니다 (원본 vs 결과)
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("원본 이미지")
        st.image(image, caption='업로드된 이미지', use_column_width=True)

    with col2:
        st.subheader("탐지 결과")

        # 로딩 스피너 표시
        with st.spinner('YOLOv8가 열심히 분석 중입니다...'):
            # 2. YOLOv8 모델 예측
            # PIL 이미지를 numpy 배열(OpenCV 형식)로 변환하여 예측에 넣습니다.
            img_array = np.array(image)
            results = model.predict(source=img_array, conf=conf_score)

            # 3. 결과 이미지 가져오기
            # results[0].plot()은 탐지된 박스가 그려진 이미지(numpy 배열, BGR)를 반환합니다.
            res_plotted = results[0].plot()

            # OpenCV의 BGR 형식을 RGB 형식으로 변환해야 Streamlit에서 올바르게 보입니다.
            res_plotted_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)

            # 4. 결과 이미지 출력
            st.image(res_plotted_rgb, caption='탐지된 결과', use_column_width=True)

            # --- 탐지된 객체 목록 출력 ---
            st.write("**탐지된 객체 목록:**")

            # 탐지된 객체의 클래스 이름을 가져옵니다.
            detected_objects = results[0].boxes.cls.tolist()  # 클래스 ID 리스트
            names = results[0].names  # 클래스 ID: 이름 딕셔너리

            if len(detected_objects) > 0:
                # 클래스 ID를 이름으로 변환하고 고유한 값만 남깁니다.
                unique_objects = set([names[int(cls_id)] for cls_id in detected_objects])

                # 결과 출력
                for obj in unique_objects:
                    st.success(f"- ✅ {obj}")
            else:
                st.info("탐지된 객체가 없습니다.")

else:
    st.info("이미지를 업로드하면 분석을 시작합니다.")

# --- 푸터 (Footer) ---
st.markdown("---")
st.markdown("Powered by Ultralytics YOLOv8 & Streamlit")