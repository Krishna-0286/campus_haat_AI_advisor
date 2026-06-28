# 🍔 Campus Haat AI Profitability Platform

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red.svg)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn%20%7C%20XGBoost%20%7C%20Prophet-orange)
![LLM](https://img.shields.io/badge/AI-Llama%203%20(Groq)-brightgreen)

## 📌 Executive Summary
The **Campus Haat AI Profitability Platform** is an end-to-end Machine Learning and Business Intelligence system designed for food delivery startups. Built on the "ML Profitability Playbook 2026," this platform replaces operational guesswork with AI-driven certainty to reduce food waste, optimize delivery routes, and maximize Monthly Recurring Revenue (MRR).

## 🚀 Core Modules & AI Architecture

**1. Demand Forecasting (Smart Kitchen)**
* **Algorithm:** Facebook Prophet (Time-Series)
* **Impact:** Predicts 7-day dish-level demand factoring in weekly seasonality and campus events (e.g., Exam Weeks) to reduce food waste by 20%.

**2. Customer Churn Prediction (Retention Radar)**
* **Algorithm:** Random Forest Classifier
* **Impact:** Analyzes order frequency, delivery delays, and ratings to assign a Churn Risk Score, enabling automated WhatsApp retention campaigns.

**3. AI Recommendation Engine (Virtual Upsell)**
* **Algorithm:** NLP (TF-IDF Vectorization) & Cosine Similarity
* **Impact:** Uses Content-Based filtering on dish ingredients/tags to suggest cross-sell items, increasing Average Order Value (AOV) without collaborative cold-start issues.

**4. Dynamic Pricing Engine (Surge Optimization)**
* **Algorithm:** XGBoost Regression
* **Impact:** Simulates price elasticity based on time-of-day and campus events to recommend the exact price point that maximizes total gross revenue.

**5. Delivery Route Optimization (Fleet Efficiency)**
* **Algorithm:** Nearest-Neighbor Heuristic (TSP) & Plotly Mapping
* **Impact:** Dynamically calculates and visualizes the absolute shortest batch delivery path for drivers, reducing fuel costs and delivery times.

**6. Subscription Analytics (Propensity-to-Buy)**
* **Algorithm:** Logistic Regression
* **Impact:** Calculates the exact probability of a user upgrading to the "Campus Haat Prime" tier, allowing highly targeted marketing to boost MRR.

**7. AI Business Advisor (Conversational BI)**
* **Algorithm:** Llama 3.3 70B (via Groq API)
* **Impact:** Injects live dashboard metrics (MRR, Churn Rate, Orders) into the LLM context window, allowing executives to chat with their data and receive strategic business advice in real-time.

---

## 🛠️ Technology Stack
* **Data Processing & EDA:** Pandas, NumPy, SQL
* **Machine Learning:** Scikit-Learn, XGBoost, Prophet
* **Front-End & Visualization:** Streamlit, Plotly Express
* **Generative AI:** Groq API (Llama 3.3)
* **Deployment:** Local Virtual Environment / Streamlit Community Cloud

---

## ⚙️ How to Run Locally

**1. Clone the repository**
```bash
git clone [https://github.com/Krishna-0286/campus-haat-ai-profitability-platform.git](https://github.com/Krishna-0286/campus-haat-ai-profitability-platform.git)
cd campus-haat-ai-profitability-platform
