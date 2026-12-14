# import necessary libraries
import pandas as pd
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import numpy as np
import random
import sys
sys.path.append('../')


ARABIC_PHONETIC = {
    'ا': 'alif',
    'ب': 'baa',
    'ت': 'taa',
    'ث': 'thaa',
    'ج': 'jeem',
    'ح': 'ḥaa',
    'خ': 'khā',
    'د': 'dāl',
    'ذ': 'dhāl',
    'ر': 'rā',
    'ز': 'zayn',
    'س': 'sīn',
    'ش': 'shīn',
    'ص': 'ṣād',
    'ض': 'ḍād',
    'ط': 'ṭā',
    'ظ': 'ẓā',
    'ع': 'ʿayn',
    'غ': 'ghayn',
    'ف': 'fā',
    'ق': 'qāf',
    'ك': 'kāf',
    'ل': 'lām',
    'م': 'mīm',
    'ن': 'nūn',
    'ه': 'hā',
    'و': 'wāw',
    'ي': 'yā'
}


class ArabicLetterQuiz:
    """Streamlit app for learning Arabic letters by drawing them."""

    STROKE_WIDTH = 20
    STROKE_COLOR = "#000"
    BG_COLOR = "#fff"
    DRAWING_MODE = "freedraw"
    REALTIME_UPDATE = True
    IMG_WIDTH = 32

    def __init__(self):
        self.df = pd.DataFrame(
            list(ARABIC_PHONETIC.items()),
            columns=['Arabic Letter', 'Phonetic']
        )
        self._init_session_state()

    # ------------------------------------------------------------------ state

    def _init_session_state(self):
        defaults = {
            'page': 1,
            'current_question': 0,
            'player_score': 0,
            'seed': random.randint(0, 1000),
            'answer': 0,
            'answer_check': False,
            'question_number': 0,
        }
        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value

    def _reset_session_state(self):
        st.session_state.current_question = 0
        st.session_state.player_score = 0
        st.session_state.seed = random.randint(0, 1000)
        st.session_state.answer = 0
        st.session_state.answer_check = False
        st.session_state.question_number = 0

    # ------------------------------------------------------------- utilities

    @staticmethod
    @st.cache_resource
    def _load_model():
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tflite_runtime.interpreter import Interpreter
        interpreter = Interpreter(model_path='app/cnn_model.tflite')
        interpreter.allocate_tensors()
        return interpreter

    @staticmethod
    def _predict(interpreter, image):
        input_details = interpreter.get_input_details()[0]
        output_details = interpreter.get_output_details()[0]
        interpreter.set_tensor(input_details['index'], image)
        interpreter.invoke()
        return interpreter.get_tensor(output_details['index'])

    @staticmethod
    def _rgb2gray(rgb):
        return np.dot(rgb[..., :3], [0.2989, 0.5870, 0.1140])

    def _generate_question(self):
        random_number = random.randint(0, len(self.df['Phonetic']) - 1)
        question = (
            "How do you write the arabic letter '"
            + self.df['Phonetic'][random_number]
            + "' ? :writing_hand:"
        )
        return {'question': question, 'correct_answer': random_number}

    def _preprocess_image(self, image_data):
        try:
            gray = self._rgb2gray(image_data)
            h, w = gray.shape
            n = self.IMG_WIDTH
            if h % n == 0 and w % n == 0:
                # block mean == cv2.INTER_AREA for integer downscale factors
                resized = gray.reshape(n, h // n, n, w // n).mean(axis=(1, 3))
            else:
                from PIL import Image
                resized = np.asarray(
                    Image.fromarray(gray.astype(np.uint8)).resize((n, n), Image.BOX)
                )
            resized = 1 - resized.astype('float32') / 255
            return resized.T  # train images are transposed
        except Exception:
            return np.zeros((self.IMG_WIDTH, self.IMG_WIDTH), dtype=np.float32)

    # ----------------------------------------------------------------- pages

    def page1(self):
        st.title("Learn the arabic letters\t:writing_hand:")

        if st.session_state.question_number == 0:
            st.write("Use the whole drawing screen for optimal results. :spiral_note_pad:")
            if st.button("Play ! :pencil2:"):
                st.session_state.page = 2
                st.experimental_rerun()
        else:
            st.subheader(
                "Your score: " + str(st.session_state.player_score)
                + " / " + str(st.session_state.question_number)
            )
            if st.button("Play again !"):
                self._reset_session_state()
                st.session_state.page = 2
                st.experimental_rerun()

    def page2(self):
        random.seed(st.session_state.seed)
        st.session_state.current_question = self._generate_question()
        st.subheader(st.session_state.current_question['question'])

        col1, col2 = st.columns(2, gap="small")
        with col1:
            canvas_result = st_canvas(
                fill_color="rgba(255, 165, 0, 0.3)",
                stroke_width=self.STROKE_WIDTH,
                stroke_color=self.STROKE_COLOR,
                background_color=self.BG_COLOR,
                background_image=None,
                update_streamlit=self.REALTIME_UPDATE,
                height=320,
                width=320,
                drawing_mode=self.DRAWING_MODE,
                point_display_radius=0,
                display_toolbar=True,
                key="full_app",
            )
            image_resized = self._preprocess_image(canvas_result.image_data)

        with col2:
            if st.button("Check :white_check_mark:"):
                if sum(sum(image_resized)) > self.IMG_WIDTH * 0.1:
                    interpreter = self._load_model()
                    image_processed = image_resized.reshape(1, self.IMG_WIDTH, self.IMG_WIDTH, 1).astype('float32')
                    probas = self._predict(interpreter, image_processed)
                    max_proba = np.max(probas)
                    answer = np.argmax(probas, axis=1)[0]

                    if max_proba < 2 / 3:
                        st.write("Unrecognized answer. Please try again.")
                    else:
                        st.session_state.answer_check = (
                            answer == st.session_state.current_question['correct_answer']
                        )
                        st.session_state.question_number += 1
                        st.session_state.player_score += st.session_state.answer_check
                        st.session_state.page = 3
                        st.experimental_rerun()
                else:
                    st.write("Please write something.")

            if st.button("Quit", type='primary'):
                st.session_state.page = 1
                st.experimental_rerun()

        if st.button("Help \t:question:"):
            st.dataframe(self.df)

    def page3(self):
        st.session_state.seed = st.session_state.seed + 1

        if st.session_state.answer_check:
            st.subheader("Well done !  \t:+1: ")
        else:
            st.subheader("That's not it. :x:")
            if st.button("It was the right answer"):
                st.write("Sorry, my mistake. :sweat_smile:")
                st.write(
                    "For optimal results, use the whole drawing screen. "
                    "Also try to draw the letter as clear as possible."
                )

        correct = st.session_state.current_question['correct_answer']
        st.subheader(
            "The letter " + str(self.df['Phonetic'][correct])
            + " is written " + str(self.df['Arabic Letter'][correct])
        )
        st.write(
            "Your score: " + str(st.session_state.player_score)
            + " / " + str(st.session_state.question_number)
        )

        if st.button("Continue"):
            st.session_state.page = 2
            st.experimental_rerun()
        elif st.button("Quit", type='primary'):
            st.session_state.page = 1
            st.experimental_rerun()

    # ------------------------------------------------------------------ run

    def run(self):
        pages = {1: self.page1, 2: self.page2, 3: self.page3}
        pages.get(st.session_state.page, self.page1)()


if __name__ == "__main__":
    ArabicLetterQuiz().run()
