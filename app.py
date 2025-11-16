# app.py — Aptipro Hybrid Streamlit app (Symbolic + Local LLM + Gemini Fallback)

import asyncio, sys
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import streamlit as st
from PIL import Image
import io, os, re
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import easyocr
import google.generativeai as genai

# ----------------- User-editable settings -----------------
from dotenv import load_dotenv
load_dotenv()  # only used for local testing, .env is ignored by git

DEFAULT_BASE_MODEL = "distilgpt2"

# Use environment variables instead of hard-coding secrets/paths
DEFAULT_ADAPTER_PATH = os.getenv(
    "ADAPTER_PATH",
    r"D:\APTINOVA\adapter_hybrid-20251111T173520Z-1-001\adapter_hybrid"
)
USE_4BIT = os.getenv("USE_4BIT", "False").lower() in ("true", "1", "yes")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-2.0-flash"
# Configure Gemini API
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY.strip())
else:
    try:
        st.warning("GEMINI_API_KEY not found — Gemini fallback disabled.")
    except:
        print("GEMINI_API_KEY not found — Gemini fallback disabled.")


PROMPT_TEMPLATE = (
    "You are AptiNova, an expert tutor in aptitude problems.\n"
    "Given the question and the symbolic solution, write a clear step-by-step solution and finish with:\n"
    "Final Answer: <answer>\n\n"
    "Question: {question}\n\nSymbolicSolution:\n{symbolic}\n\nSolution:"
)
# ----------------------------------------------------------


st.set_page_config(page_title="AptiNova (Hybrid)", layout="centered")
st.title("🧠 AptiNova - Aptitude Solver")

# Sidebar Settings
st.sidebar.header("Settings")
base_model = st.sidebar.text_input("Base model", DEFAULT_BASE_MODEL)
adapter_path = st.sidebar.text_input("Adapter path", DEFAULT_ADAPTER_PATH)
use_4bit = st.sidebar.checkbox("Use 4-bit model (QLoRA)", value=USE_4BIT)
max_new_tokens = st.sidebar.slider("LLM generation tokens", 80, 512, 200)

# Gemini API Configuration
# genai.configure(api_key=GEMINI_API_KEY)

# --- OCR setup ---
@st.cache_resource
def get_ocr_reader():
    return easyocr.Reader(["en"], gpu=torch.cuda.is_available())

ocr_reader = get_ocr_reader()

def ocr_image(img: Image.Image) -> str:
    arr = np.array(img.convert("RGB"))
    text_lines = ocr_reader.readtext(arr, detail=0)
    return "\n".join(text_lines).strip()

# --- Topic detection & symbolic solvers ---
def detect_topic(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["profit", "loss", "discount", "mark"]):
        return "profit_loss"
    if "average" in t or "mean" in t:
        return "average"
    if "ratio" in t or ":" in t:
        return "ratio"
    if any(k in t for k in ["work", "days", "together", "alone"]):
        return "time_work"
    return "unknown"

def find_numbers(text):
    nums = re.findall(r"-?\d+\.?\d*", text)
    return [float(x) if '.' in x else int(x) for x in nums]

def solve_profit_loss(text):
    text = text.lower()
    nums = find_numbers(text)

    # Discount / Marked Price
    if any(k in text for k in ["discount", "marked", "mark price"]):
        if len(nums) >= 3:
            cost = marked = disc = None
            cost_match = re.search(r"(?:cost|cp)[^\d]*(\d+\.?\d*)", text)
            marked_match = re.search(r"(?:mark|mp)[^\d]*(\d+\.?\d*)", text)
            disc_match = re.search(r"(?:discount)[^\d]*(\d+\.?\d*)", text)
            if cost_match: cost = float(cost_match.group(1))
            if marked_match: marked = float(marked_match.group(1))
            if disc_match: disc = float(disc_match.group(1))
            if cost is None or marked is None or disc is None:
                cost, marked, disc = nums[:3]
            sp = marked * (1 - disc / 100.0)
            profit = sp - cost
            pct = abs(profit / cost * 100)
            result_type = "Profit" if profit > 0 else "Loss"
            sym = (
                f"Cost = {cost}\nMarked = {marked}\nDiscount% = {disc}\n"
                f"SP = {sp}\n{result_type} = {abs(profit)}\n{result_type}% = {pct:.2f}%"
            )
            return sym, f"{pct:.2f}%"

    # Explicit CP and SP
    cp_match = re.search(r"(?:cost(?: price)?|cp)\s*(?:is|=)?\s*(\d+\.?\d*)", text)
    sp_match = re.search(r"(?:sell(?:ing)?(?: price)?|sp)\s*(?:is|=)?\s*(\d+\.?\d*)", text)
    cp = float(cp_match.group(1)) if cp_match else None
    sp = float(sp_match.group(1)) if sp_match else None

    if cp is not None and sp is not None:
        diff = sp - cp
        pct = abs(diff / cp * 100)
        result_type = "Profit" if diff > 0 else "Loss" if diff < 0 else "No Profit, No Loss"
        sym = (
            f"Cost = {cp}\nSP = {sp}\n{result_type} = {abs(diff)}\n{result_type}% = {pct:.2f}%"
            if result_type != "No Profit, No Loss" else f"Cost = {cp}\nSP = {sp}\nNo Profit, No Loss"
        )
        return sym, f"{pct:.2f}%" if diff != 0 else "0%"

    # If only numbers given
    if len(nums) >= 2:
        n1, n2 = nums[0], nums[1]
        sp, cp = (n1, n2) if n1 > n2 else (n2, n1)
        diff = sp - cp
        pct = abs(diff / cp * 100)
        result_type = "Profit" if diff > 0 else "Loss"
        sym = f"Cost = {cp}\nSP = {sp}\n{result_type} = {abs(diff)}\n{result_type}% = {pct:.2f}%"
        return sym, f"{pct:.2f}%"

    return None, None

def solve_average(text):
    nums = find_numbers(text)
    if nums:
        avg = sum(nums) / len(nums)
        sym = f"Numbers = {nums}\nSum = {sum(nums)}\nCount = {len(nums)}\nAverage = {avg:.2f}"
        return sym, f"{avg:.2f}"
    return None, None

def solve_ratio(text):
    m = re.search(r"(\d+)\s*:\s*(\d+)", text)
    if m:
        x, y = int(m.group(1)), int(m.group(2))
        nums = find_numbers(text)
        total = next((n for n in nums if n not in (x, y)), None)
        if total:
            a = total * x / (x + y)
            b = total * y / (x + y)
            sym = f"Ratio = {x}:{y}\nTotal = {total}\nA = {a:.2f}, B = {b:.2f}"
            return sym, f"A={a:.2f}, B={b:.2f}"
    return None, None

def solve_time_work(text):
    nums = find_numbers(text)
    if len(nums) >= 2:
        a, t = nums[0], nums[1]
        r_a = 1 / a if a else 0
        r_ab = 1 / t if t else 0
        r_b = r_ab - r_a
        if r_b > 0:
            days_b = 1 / r_b
            sym = f"A alone = {a} days (rate {r_a:.3f})\nA+B together = {t} days (rate {r_ab:.3f})\nB = {days_b:.2f} days"
            return sym, f"{days_b:.2f} days"
    return None, None

def symbolic_solve(text):
    topic = detect_topic(text)
    if topic == "profit_loss": return solve_profit_loss(text)
    if topic == "average": return solve_average(text)
    if topic == "ratio": return solve_ratio(text)
    if topic == "time_work": return solve_time_work(text)
    return None, None

# --- Gemini fallback ---
def gemini_explain(question: str) -> str:
    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(
            f"You are Aptipro, an aptitude tutor.\n"
            f"Solve the following question step by step and end with 'Final Answer: <answer>'.\n\n"
            f"Question: {question}"
        )
        return response.text
    except Exception as e:
        return f"Time Limit exceeded ,Please retry with other input: {str(e)}"

# --- LLM explainer ---
@st.cache_resource(show_spinner=False)
def load_llm(base_model_name, adapter_path, use_4bit):
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path if os.path.exists(adapter_path) else base_model_name,
        use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    if use_4bit:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(base_model_name, quantization_config=bnb, device_map="auto")
    else:
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype=dtype, device_map="auto")

    model.resize_token_embeddings(len(tokenizer))

    if os.path.exists(adapter_path):
        try:
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        except Exception as e:
            st.warning("⚠️ Adapter load failed: " + str(e))

    return tokenizer, model.eval()

with st.spinner("Loading local explainer model..."):
    tokenizer, llm_model = load_llm(base_model, adapter_path, use_4bit)

def llm_explain(question, symbolic, max_new_tokens=200):
    prompt = PROMPT_TEMPLATE.format(question=question, symbolic=symbolic)
    inputs = tokenizer(prompt, return_tensors="pt").to(llm_model.device)
    with torch.no_grad():
        outputs = llm_model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=True, top_p=0.9, temperature=0.7,
            eos_token_id=tokenizer.eos_token_id
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    sol = text[len(prompt):].strip() if text.startswith(prompt) else text.strip()
    if "Final Answer:" not in sol and symbolic:
        sol += f"\n\nFinal Answer: {symbolic.splitlines()[-1]}"
    return sol

# --- UI ---
st.header("Input")
col1, col2 = st.columns([3, 1])
with col1:
    question_input = st.text_area("Type or paste the question:", height=200)
    uploaded_file = st.file_uploader("Or upload an image", type=["png", "jpg", "jpeg", "webp"])
with col2:
    if st.button("Use Sample"):
        question_input = "A and B together can do a job in 6 days. A alone can do it in 10 days. How long for B alone?"
        st.experimental_rerun()

if uploaded_file:
    try:
        img = Image.open(io.BytesIO(uploaded_file.read()))
        st.image(img, caption="Uploaded Image", use_column_width=True)
        ocr_text = ocr_image(img)
        st.subheader("Extracted Text (OCR):")
        st.text_area("", value=ocr_text, height=120)
        if not question_input.strip():
            question_input = ocr_text
    except Exception as e:
        st.error("OCR failed: " + str(e))

# --- Solver ---
if st.button("Solve"):
    if not question_input.strip():
        st.warning("Please provide a question.")
    else:
        with st.spinner("Solving symbolically..."):
            symbolic, answer = symbolic_solve(question_input)

        if symbolic:
            st.subheader("🧮 Symbolic Solution")
            st.code(symbolic)

            with st.spinner("Generating Explanation..."):
                explanation = llm_explain(question_input, symbolic, max_new_tokens=max_new_tokens)
            st.subheader("💡 Step-by-Step Explanation")
            st.code(explanation)

            # ✅ Final Answer displayed only once
            final_match = re.search(r"Final Answer:\s*(.*)", explanation)
            final_answer = final_match.group(1).strip() if final_match else answer
            if final_answer:
                st.success(f"✅ Final Answer: {final_answer}")

        else:
            st.warning("Deep diving to the Model to get accurate solution....")
            with st.spinner("Querying our Model..."):
                gemini_sol = gemini_explain(question_input)
            st.subheader("💡 Detailed Explanation")
            st.code(gemini_sol)
            final_match = re.search(r"Final Answer:\s*(.*)", gemini_sol)
            final_answer = final_match.group(1).strip() if final_match else None
            if final_answer:
                st.success(f"✅ Final Answer: {final_answer}")
