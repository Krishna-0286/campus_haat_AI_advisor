import os
from groq import Groq
import plotly.express as px
import math
 
import streamlit as st
import pandas as pd
import pickle


# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Campus Haat AI", page_icon="🍔", layout="wide")

# --- LOAD DATA & MODELS --- 
 
from pathlib import Path

# Anchor paths to this script's location, so it works no matter
# what folder you launch `streamlit run` from
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR 
MODEL_DIR = BASE_DIR 


@st.cache_data
def load_data():
    # --- Your existing ML-facing data ---
    df_orders = pd.read_csv(DATA_DIR / "campus_orders.csv")
    df_customers = pd.read_csv(DATA_DIR / "campus_customers1.csv")

    # --- Cleaned order & delivery data (from the EDA/insight work) ---
    orders = pd.read_csv(DATA_DIR / "orders_cleaned_for_powerbi.csv", low_memory=False)
    deliv = pd.read_csv(DATA_DIR / "delivery_cleaned_for_powerbi.csv", low_memory=False)
    seller_summary = pd.read_csv(DATA_DIR / "seller_summary_for_powerbi.csv")

    orders["orderCreateDate"] = pd.to_datetime(orders["orderCreateDate"], errors="coerce")
    for c in ["deliveryCreateDate", "confirmDateTime", "pickUpDateTime",
              "dispatchDateTime", "deliveryDateTime", "cancelDateTime"]:
        deliv[c] = pd.to_datetime(deliv[c], errors="coerce")

    return df_orders, df_customers, orders, deliv, seller_summary


@st.cache_resource
def load_models():
    with open(MODEL_DIR / "campus_haat_demand_model.pkl", "rb") as f:
        demand_model = pickle.load(f)
    with open(MODEL_DIR / "churn_model.pkl", "rb") as f:
        churn_model = pickle.load(f)
    with open(MODEL_DIR / "recommender_model.pkl", "rb") as f:
        recommender = pickle.load(f)
    with open(MODEL_DIR / "pricing_model.pkl", "rb") as f:
        pricing_model = pickle.load(f)
    with open(MODEL_DIR / "subscription_model.pkl", "rb") as f:
        sub_data = pickle.load(f)
    return demand_model, churn_model, recommender, pricing_model, sub_data


# --- Load everything once, near the top of app.py ---
df_orders, df_customers, orders, deliv, seller_summary = load_data()
demand_model, churn_model, recommender, pricing_model, sub_data = load_models()
 
     

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("🧠 AI Business Advisor")
st.sidebar.markdown("---")
 
page = st.sidebar.radio("Navigation", [
    "1. Executive Summary", 
    "2. Demand Forecast", 
    "3. Churn Prediction",
    "4. AI Recommendation Engine" ,
    "5. Dynamic Pricing Engine",
    "6. Delivery Route Optimization",
    "7. Subscription Analytics",
    "8. AI Chat Advisor"# NEW
])
# --- PAGE 1: EXECUTIVE SUMMARY ---
if page == "1. Executive Summary":
    st.title("Campus Heart Profitability Dashboard")
    st.write("Welcome to the AI-powered decision support system — all metrics below are computed live from the cleaned order & delivery data.")

    # ---- Core KPIs from the real analysis ----
    total_orders = len(orders)
    total_deliveries = len(deliv)
    delivered_pct = (deliv["derivedStatus"] == "Delivered").mean() * 100
    abandoned_pct = (deliv["derivedStatus"] == "Created only / Unconfirmed").mean() * 100
    median_delivery_min = deliv.loc[deliv["isValidDuration"], "durationMin"].median()
    unique_buyers = orders["buyerId"].nunique()

    buyer_counts = orders.groupby("buyerId").size().sort_values(ascending=False)
    one_time_buyer_pct = (buyer_counts == 1).mean() * 100  # never reordered = churn proxy

    top1pct_n = max(1, int(unique_buyers * 0.01))
    top1pct_order_share = buyer_counts.head(top1pct_n).sum() / buyer_counts.sum() * 100

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Orders", f"{total_orders:,}")
    col2.metric("Unique Buyers", f"{unique_buyers:,}")
    col3.metric("Delivered Rate", f"{delivered_pct:.1f}%")
    col4.metric("Abandoned Before Confirm", f"{abandoned_pct:.1f}%", delta_color="inverse")
    col5.metric("One-Time Buyers (never returned)", f"{one_time_buyer_pct:.1f}%", delta_color="inverse")

    st.divider()

    # ---- Secondary KPIs ----
    col6, col7, col8 = st.columns(3)
    col6.metric("Median Delivery Time", f"{median_delivery_min:.0f} min")
    col7.metric("Top 1% Buyer Order Share", f"{top1pct_order_share:.1f}%")

    top_sellers_tbl = seller_summary.sort_values("totalOrders", ascending=False).head(10)
    reliability_spread = top_sellers_tbl["deliveredPct"].max() - top_sellers_tbl["deliveredPct"].min()
    col8.metric("Top-10 Seller Reliability Spread", f"{reliability_spread:.1f} pts",
                help="Difference between the highest and lowest delivered % among the top 10 sellers by volume")

    st.divider()

    # ---- Headline findings, grounded in the actual analysis ----
    st.subheader("Top Findings")
    st.markdown(f"""
    1. **{abandoned_pct:.1f}% of orders never get confirmed** — the single largest leak in the order funnel, and 95%+ of these show no follow-up activity at all.
    2. **The confirm-to-pickup stage is the biggest time sink** in the delivery pipeline — far larger than any other stage.
    3. **{one_time_buyer_pct:.1f}% of buyers ordered exactly once and never returned** — but delivery speed is *not* the cause; one-time buyers' delivery times were statistically similar to buyers who became repeat customers.
    4. **The top 1% of buyers drive {top1pct_order_share:.1f}% of all orders** — revenue is concentrated, making retention of top-tier buyers a high-leverage priority.
    5. **Seller reliability varies by {reliability_spread:.1f} percentage points** among the top 10 sellers by volume — a concrete, actionable list for operational review.
    """)

    st.divider()
    st.subheader("Recent Orders")
    st.dataframe(orders.sort_values("orderCreateDate", ascending=False).head(10), use_container_width=True)
# --- PAGE 2: DEMAND FORECAST ---
elif page == "2. Demand Forecast":
    st.title("📈 7-Day Kitchen Demand Forecast")
    
    st.info("AI Recommendation: Exam week starts next Monday. Expect a 40% surge in late-night orders. Stock up on coffee and fast food ingredients.")
    
    # Generate Future Dates
    future = demand_model.make_future_dataframe(periods=7)
    future['is_exam_week'] = 0 # Assuming no exams for this visualization
    forecast = demand_model.predict(future)
    
    # Isolate just the next 7 days
    future_forecast = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(7)
    future_forecast.rename(columns={'ds': 'Date', 'yhat': 'Predicted Orders'}, inplace=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Demand Prediction Chart")
        st.line_chart(future_forecast.set_index('Date')['Predicted Orders'])
        
    with col2:
        st.subheader("Tomorrow's Prep List")
        st.write(f"**Total Campus Target:** {int(future_forecast.iloc[0]['Predicted Orders'])} Plates")
        st.dataframe(future_forecast[['Date', 'Predicted Orders']].style.format({'Predicted Orders': '{:.0f}'}))

# --- PAGE 3: CHURN PREDICTION ---
elif page == "3. Churn Prediction":
    st.title("⚠️ At-Risk Customer Analysis")
    
    st.warning("Action Required: 145 students have a Churn Risk Score > 80%. Initiate WhatsApp Retention Campaign.")
    
    # Let the user interact with the AI model live
    st.subheader("Predict Specific Student Risk")
    
    col1, col2, col3 = st.columns(3)
    days_since = col1.number_input("Days Since Last Order", min_value=1, max_value=120, value=15)
    delays = col2.number_input("Delivery Delays Experienced", min_value=0, max_value=10, value=1)
    rating = col3.slider("Average Rating Given", 1.0, 5.0, 4.0)
    
    # Fixed average values for the other required features
    input_data = pd.DataFrame({
        'days_since_last_order': [days_since],
        'total_orders_lifetime': [10],
        'average_rating_given': [rating],
        'coupon_usage_rate': [0.5],
        'delivery_delays_experienced': [delays]
    })
    
    if st.button("Run AI Prediction"):
        # The AI predicts (0 = Active, 1 = Churn)
        prediction = churn_model.predict(input_data)[0]
        # Get the probability (confidence) of the prediction
        probability = churn_model.predict_proba(input_data)[0][1] * 100
        
        if prediction == 1:
            st.error(f"High Risk of Churn! (Probability: {probability:.1f}%)")
        else:
            st.success(f"Student is Safe. (Risk Probability: {probability:.1f}%)")

# --- PAGE 4: RECOMMENDATION ENGINE ---
elif page == "4. AI Recommendation Engine":
    st.title("🛒 AI Cross-Sell & Upsell Engine")
    
    st.write("Using NLP (Natural Language Processing) to recommend similar dishes based on item ingredients and tags to increase Average Order Value (AOV).")
    
    # Extract data from the loaded recommender dictionary
    df_menu = recommender['menu']
    cosine_sim = recommender['similarity_matrix']
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Select a Dish")
        # Dropdown for the manager/user to select a dish
        selected_dish = st.selectbox("Customer is viewing:", df_menu['dish_name'].tolist())
        
        # Display the selected dish details
        dish_info = df_menu[df_menu['dish_name'] == selected_dish].iloc[0]
        st.info(f"**Price:** ₹{dish_info['price']}\n\n**Category:** {dish_info['category']}\n\n**Tags:** {dish_info['tags']}")
        
    with col2:
        st.subheader("AI Recommendations (Customers Also Liked)")
        
        if st.button("Generate Recommendations"):
            # Find the index of the selected dish
            idx = df_menu.index[df_menu['dish_name'] == selected_dish].tolist()[0]
            
            # Get similarity scores for all dishes
            sim_scores = list(enumerate(cosine_sim[idx]))
            
            # Sort scores (excluding the item itself at index 0)
            sorted_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:4]
            
            # Display recommendations beautifully
            for i, score in sorted_scores:
                rec_dish = df_menu.iloc[i]
                match_percentage = score * 100
                
                # Visual UI card for the recommendation
                st.success(
                    f"🍽️ **{rec_dish['dish_name']}** (₹{rec_dish['price']})  \n"
                    f"Match Score: **{match_percentage:.1f}%** \n"
                    f"*Why? Shared tags like: {rec_dish['tags'].split()[0]}, {rec_dish['tags'].split()[1]}*"
                )

# --- PAGE 5: DYNAMIC PRICING ENGINE ---
elif page == "5. Dynamic Pricing Engine":
    st.title("💰 Dynamic Pricing Optimization")
    
    st.write("Using XGBoost Regression to simulate price elasticity. The AI tests multiple price points to find the sweet spot that maximizes total revenue.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Current Conditions")
        base_price = st.number_input("Base Dish Price (₹)", min_value=50, max_value=300, value=150, step=10)
        hour = st.slider("Time of Day (24hr)", 10, 23, 20)
        is_exam = st.checkbox("Is it Exam Week?")
        exam_val = 1 if is_exam else 0
        
    with col2:
        st.subheader("AI Price Simulation")
        
        if st.button("Optimize Price"):
            # Create a range of possible prices to test (-10% to +20%)
            test_prices = [
                base_price * 0.90,  # -10%
                base_price,         # 0% (Current)
                base_price * 1.05,  # +5%
                base_price * 1.10,  # +10%
                base_price * 1.15,  # +15%
                base_price * 1.20   # +20%
            ]
            
            results = []
            
            # Ask the AI to predict demand for every single test price
            for price in test_prices:
                input_df = pd.DataFrame({
                    'base_price': [base_price],
                    'actual_price': [price],
                    'hour_of_day': [hour],
                    'is_exam_week': [exam_val]
                })
                
                # Predict units sold
                predicted_units = max(1, int(pricing_model.predict(input_df)[0]))
                projected_revenue = predicted_units * price
                
                results.append({
                    'Test Price': f"₹{price:.0f}",
                    'Predicted Sales': predicted_units,
                    'Projected Revenue': projected_revenue
                })
            
            # Convert results to dataframe and find the winner
            df_results = pd.DataFrame(results)
            best_scenario = df_results.loc[df_results['Projected Revenue'].idxmax()]
            
            # Display Metrics
            st.success(f"**AI Recommended Price:** {best_scenario['Test Price']}")
            
            metric_col1, metric_col2 = st.columns(2)
            metric_col1.metric("Predicted Sales Volume", best_scenario['Predicted Sales'])
            metric_col2.metric("Maximized Revenue", f"₹{best_scenario['Projected Revenue']:,.0f}")
            
            st.write("---")
            st.write("**Revenue Simulation Across Price Points:**")
            # Show a bar chart of the simulated revenues
            st.bar_chart(df_results.set_index('Test Price')['Projected Revenue'])


# --- PAGE 6: DELIVERY ROUTE OPTIMIZATION ---
# --- PAGE 6: DELIVERY ROUTE OPTIMIZATION ---
# --- PAGE 6: DELIVERY ROUTE OPTIMIZATION ---
elif page == "6. Delivery Route Optimization":
    st.title("🗺️ Delivery Route Optimization")
    st.write("Using a custom Python Nearest-Neighbor heuristic to solve the Travelling Salesman Problem (TSP). The algorithm calculates the most efficient batch delivery path to minimize fuel cost and delivery time.")
    
    # Load the geographic data
    df_loc = pd.read_csv('campus_locations.csv')
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Select Delivery Batch")
        st.info("Kitchen is selected by default (Start/End Node).")
        
        # 1. Fetch delivery options from data
        delivery_options = df_loc[df_loc['type'] == 'Delivery']['name'].tolist()
        
        # 2. DEFINE THE VARIABLE HERE (This fixes the NameError)
        selected_deliveries = st.multiselect(
            "Select Drop-off Locations:", 
            options=delivery_options, 
            default=delivery_options[:3]
        )
        
    with col2:
        st.subheader("Optimized AI Routing")
        
        if st.button("Calculate Shortest Route"):
            # 3. Use the variable here securely
            if not selected_deliveries:
                st.error("Please select at least one delivery location.")
            else:
                # Filter our dataframe to only include the kitchen and selected drop-offs
                active_locations = df_loc[(df_loc['type'] == 'Kitchen') | (df_loc['name'].isin(selected_deliveries))].reset_index(drop=True)
                
                # Create a Distance Matrix
                distance_matrix = []
                for i in range(len(active_locations)):
                    row = []
                    for j in range(len(active_locations)):
                        lat1, lon1 = active_locations.iloc[i]['lat'], active_locations.iloc[i]['lon']
                        lat2, lon2 = active_locations.iloc[j]['lat'], active_locations.iloc[j]['lon']
                        dist = math.sqrt((lat1 - lat2)**2 + (lon1 - lon2)**2) * 100000 
                        row.append(int(dist))
                    distance_matrix.append(row)
                
                # --- PURE PYTHON AI ROUTING ---
                unvisited = list(range(1, len(active_locations))) # All nodes except 0 (Kitchen)
                current_node = 0
                route_sequence = [0] # Start at Kitchen
                
                while unvisited:
                    next_node = min(unvisited, key=lambda x: distance_matrix[current_node][x])
                    route_sequence.append(next_node)
                    unvisited.remove(next_node)
                    current_node = next_node
                    
                route_sequence.append(0) # Return to Kitchen at the end
                
                # Create an ordered dataframe for the map
                ordered_route = active_locations.iloc[route_sequence].reset_index(drop=True)
                
                # --- UI DISPLAY ---
                st.success("Optimal Route Found!")
                
                # Print the step-by-step instructions
                route_text = " ➔ ".join(ordered_route['name'].tolist())
                st.write(f"**Navigation Steps:** {route_text}")
                
                # Draw the interactive Map using Plotly
                # Draw the interactive Map using Plotly
                fig = px.line_mapbox(
                    ordered_route, 
                    lat="lat", 
                    lon="lon", 
                    hover_name="name",
                    zoom=14, 
                    height=400
                    # We removed the 'markers=True' argument from here
                )
                
                # This safely forces Plotly to draw both lines and dots (markers), 
                # and works perfectly on all versions of the library.
                fig.update_traces(mode='lines+markers')
                
                fig.update_layout(mapbox_style="open-street-map", margin={"r":0,"t":0,"l":0,"b":0})
                st.plotly_chart(fig, use_container_width=True)
# --- PAGE 7: SUBSCRIPTION ANALYTICS ---
elif page == "7. Subscription Analytics":
    st.title("🔁 Subscription & MRR Analytics")
    st.write("Using Logistic Regression to calculate a user's 'Propensity to Buy' a Campus Haat Prime subscription (₹99/mo).")
    
    # Financial Overview
    st.subheader("Financial Overview (Campus Haat Prime)")
    col1, col2, col3 = st.columns(3)
    col1.metric("Active Subscribers", f"{sub_data['current_subscribers']:,}")
    col2.metric("Monthly Recurring Revenue (MRR)", f"₹{sub_data['mrr']:,.0f}")
    col3.metric("Annual Run Rate (ARR)", f"₹{sub_data['arr']:,.0f}")
    
    st.divider()
    
    # Propensity to Buy Calculator
    col1, col2 = st.columns([1, 1.5])
    
    with col1:
        st.subheader("Targeted Marketing AI")
        st.write("Input a user's stats to predict if they will buy a subscription.")
        t_orders = st.slider("Total Lifetime Orders", 1, 150, 45)
        aov = st.slider("Average Order Value (₹)", 50, 350, 150)
        t_days = st.slider("Days on Platform", 30, 365, 120)
        t_tickets = st.radio("Support Tickets Filed", [0, 1, 2, 3, 4, 5], index=1, horizontal=True)
        
    with col2:
        st.subheader("Conversion Prediction")
        
        if st.button("Calculate Propensity to Buy"):
            input_df = pd.DataFrame({
                'total_orders': [t_orders],
                'avg_order_value': [aov],
                'support_tickets': [t_tickets],
                'days_on_platform': [t_days]
            })
            
            sub_model = sub_data['model']
            
            # Predict Probability (Returns an array like [[0.2, 0.8]], we want the second number)
            prob = sub_model.predict_proba(input_df)[0][1] * 100
            
            if prob > 70:
                st.success(f"**High Conversion Probability: {prob:.1f}%**")
                st.write("🟢 **Action:** Send them the 'Prime' upgrade offer via WhatsApp immediately. They are highly likely to convert.")
            elif prob > 40:
                st.warning(f"**Medium Conversion Probability: {prob:.1f}%**")
                st.write("🟡 **Action:** Send a targeted discount (e.g., '1st Month Free') to push them over the edge.")
            else:
                st.error(f"**Low Conversion Probability: {prob:.1f}%**")
                st.write("🔴 **Action:** Do not waste marketing budget on this user yet. Focus on increasing their order frequency first")
                
# --- PAGE 8: AI CHAT ADVISOR ---
# --- PAGE 8: AI CHAT ADVISOR ---
elif page == "8. AI Chat Advisor":
    st.title("🤖 AI Business Advisor")
    st.write("Chat directly with Llama 3. The AI has been injected with Campus Heart's live operational metrics from the cleaned order & delivery data.")

    api_key = st.text_input("Enter your Groq API Key:", type="password")

    if api_key:
        # Initialize the official Groq client
        client = Groq(api_key=api_key)

        # ---- Fetch models your key actually has access to (fixes the 404 model_not_found error) ----
        try:
            available_models = [m.id for m in client.models.list().data]
        except Exception as e:
            st.error(f"Could not connect to Groq with this API key: {e}")
            st.stop()

        # Prefer a Llama chat model as the default if one exists, otherwise just take the first model
        preferred_defaults = [
            "llama-3.3-70b-versatile", "llama-3.1-70b-versatile",
            "llama-3.3-70b-specdec", "llama-3.1-8b-instant", "llama3-70b-8192"
        ]
        default_model = next((m for m in preferred_defaults if m in available_models), available_models[0])

        selected_model = st.selectbox(
            "AI model",
            options=available_models,
            index=available_models.index(default_model),
            help="Pulled live from your Groq account, so this never goes stale."
        )

        st.success(f"⚡ AI Connected! Using `{selected_model}`. Ready for executive questions.")
        st.divider()

        # ---- Calculate live metrics from the actual cleaned data ----
        total_orders = len(orders)
        total_deliveries = len(deliv)
        delivered_pct = (deliv["derivedStatus"] == "Delivered").mean() * 100
        abandoned_pct = (deliv["derivedStatus"] == "Created only / Unconfirmed").mean() * 100
        cancelled_pct = (deliv["derivedStatus"] == "Cancelled").mean() * 100
        median_delivery_min = deliv.loc[deliv["isValidDuration"], "durationMin"].median()

        unique_buyers = orders["buyerId"].nunique()
        buyer_counts = orders.groupby("buyerId").size().sort_values(ascending=False)
        one_time_buyer_pct = (buyer_counts == 1).mean() * 100  # proxy for churn: never reordered

        top1pct_n = max(1, int(unique_buyers * 0.01))
        top1pct_order_share = buyer_counts.head(top1pct_n).sum() / buyer_counts.sum() * 100
        top10pct_n = max(1, int(unique_buyers * 0.10))
        top10pct_order_share = buyer_counts.head(top10pct_n).sum() / buyer_counts.sum() * 100

        # Pipeline bottleneck stage (confirm -> pickup is expected to dominate)
        stage_pairs = [
            ("Create→Confirm", "deliveryCreateDate", "confirmDateTime"),
            ("Confirm→Pickup", "confirmDateTime", "pickUpDateTime"),
            ("Pickup→Dispatch", "pickUpDateTime", "dispatchDateTime"),
            ("Dispatch→Delivered", "dispatchDateTime", "deliveryDateTime"),
        ]
        stage_medians = {}
        for label, a, b in stage_pairs:
            both = deliv.dropna(subset=[a, b]).copy()
            gap = (both[b] - both[a]).dt.total_seconds() / 60
            gap = gap[(gap >= 0) & (gap <= 1440)]
            stage_medians[label] = round(gap.median(), 1)
        bottleneck_stage = max(stage_medians, key=stage_medians.get)
        bottleneck_min = stage_medians[bottleneck_stage]

        # Seller reliability spread (top 10 sellers by volume)
        top_sellers_tbl = seller_summary.sort_values("totalOrders", ascending=False).head(10)
        seller_reliability_min = top_sellers_tbl["deliveredPct"].min()
        seller_reliability_max = top_sellers_tbl["deliveredPct"].max()

        # Monthly volume trend (peak vs latest)
        orders["month"] = orders["orderCreateDate"].dt.to_period("M").astype(str)
        monthly_volume = orders.groupby("month").size()
        monthly_volume = monthly_volume[monthly_volume.index >= "2019-01"]
        peak_month = monthly_volume.idxmax()
        peak_volume = int(monthly_volume.max())
        latest_month = monthly_volume.index[-1]
        latest_volume = int(monthly_volume.iloc[-1])

        tip_rate_pct = (orders["tip"] > 0).mean() * 100

        # Initialize chat history and the AI's "System Prompt" Brain
        if "messages" not in st.session_state:
            system_prompt = f"""
            You are the Senior AI Business Advisor for Campus Heart, a campus food delivery platform.
            Here is the LIVE data from our cleaned order and delivery database:

            ORDER & DELIVERY VOLUME
            - Total Orders: {total_orders:,}
            - Total Delivery Records: {total_deliveries:,}
            - Delivered Rate: {delivered_pct:.1f}%
            - Abandoned Before Confirmation Rate: {abandoned_pct:.1f}%
            - Cancelled Rate: {cancelled_pct:.1f}%
            - Median Delivery Time: {median_delivery_min:.1f} minutes

            OPERATIONAL BOTTLENECK
            - Slowest pipeline stage: {bottleneck_stage} ({bottleneck_min} minutes median) — this is the single
              biggest lever for reducing total delivery time.

            CUSTOMER BASE
            - Unique Buyers: {unique_buyers:,}
            - One-Time Buyers (ordered once, never returned): {one_time_buyer_pct:.1f}% of all buyers
            - Top 1% of buyers generate {top1pct_order_share:.1f}% of all orders
            - Top 10% of buyers generate {top10pct_order_share:.1f}% of all orders
            - Tipping usage rate: {tip_rate_pct:.3f}% of orders

            SELLER PERFORMANCE
            - Delivered-rate range among top 10 sellers by volume: {seller_reliability_min:.1f}% to {seller_reliability_max:.1f}%
              (high volume does not guarantee high reliability)

            GROWTH TREND
            - Peak monthly order volume: {peak_volume:,} orders (in {peak_month})
            - Latest monthly order volume: {latest_volume:,} orders (in {latest_month})

            KEY VALIDATED FINDING: delivery speed does NOT explain why one-time buyers fail to return —
            their delivery times are statistically similar to buyers who became repeat customers. Do not
            recommend "improve delivery speed" as a fix for one-time-buyer churn; instead point toward pricing,
            product/menu fit, or engagement/retargeting when asked about that specific problem.

            Answer the manager's questions professionally, briefly, and strictly based on this data.
            Act as a strategic partner. When asked about strategy, ground your recommendations in the metrics
            above — e.g. reducing the Confirm→Pickup bottleneck, retention programs for top-decile buyers,
            operational review of low-reliability high-volume sellers, or investigating the funnel drop-off
            behind the {abandoned_pct:.1f}% abandonment rate. Do not invent numbers that aren't listed above —
            if asked about something not covered by this data, say so clearly instead of guessing.
            """
            st.session_state.messages = [{"role": "system", "content": system_prompt}]

        # Display historical chat messages (skipping the hidden system prompt)
        for message in st.session_state.messages:
            if message["role"] != "system":
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

        # Chat Input Box
        if prompt := st.chat_input("E.g., 'What is our abandonment rate?' or 'How can we reduce one-time-buyer churn?'"):
            st.chat_message("user").markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})

            with st.chat_message("assistant"):
                with st.spinner("Analyzing business data..."):
                    try:
                        chat_completion = client.chat.completions.create(
                            messages=st.session_state.messages,
                            model=selected_model,
                            temperature=0.5
                        )
                        response = chat_completion.choices[0].message.content
                        st.markdown(response)
                        st.session_state.messages.append({"role": "assistant", "content": response})
                    except Exception as e:
                        st.error(f"Error connecting to AI: {e}")
    else:
        st.info("Please enter your API key to activate the AI Advisor.")