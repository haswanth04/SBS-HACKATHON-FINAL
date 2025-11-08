import streamlit as st
import requests
import pandas as pd
import re
import traceback

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="TrustGuard AI",
    layout="wide",
    initial_sidebar_state="collapsed",
)

API = "http://127.0.0.1:8000"


# ===================== UTILS =====================
def highlight_suspicious(text: str, suspicious_words: list[str]) -> str:
    """
    Wrap suspicious tokens with a red bold span.
    Longest-first replacement to avoid overlaps. Case-insensitive.
    """
    if not text or not suspicious_words:
        return text

    uniq = sorted(
        {w.strip() for w in suspicious_words if w and w.strip()},
        key=lambda s: len(s),
        reverse=True,
    )

    html = text
    for tok in uniq:
        try:
            pattern = re.compile(re.escape(tok), flags=re.IGNORECASE)
            html = pattern.sub(
                lambda m: (
                    "<span style='color:#d71a1a; font-weight:600'>"
                    f"{m.group(0)}"
                    "</span>"
                ),
                html,
            )
        except Exception:
            continue
    return html


def post_with_errors(url: str, **kwargs):
    try:
        return requests.post(url, **kwargs)
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to backend server. Make sure it runs at http://127.0.0.1:8000")
    except requests.exceptions.Timeout:
        st.error("❌ Request timed out.")
    except Exception as e:
        st.error(f"❌ Error: {e}")
        st.code(traceback.format_exc())
    return None


def get_with_errors(url: str, **kwargs):
    try:
        return requests.get(url, **kwargs)
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to backend server. Make sure it runs at http://127.0.0.1:8000")
    except requests.exceptions.Timeout:
        st.error("❌ Request timed out.")
    except Exception as e:
        st.error(f"❌ Error: {e}")
        st.code(traceback.format_exc())
    return None


# ===================== PERSISTENT TOKEN VERIFY (SOFT) =====================
if "token" in st.session_state:
    try:
        headers_soft = {"Authorization": f"Bearer {st.session_state['token']}"}
        r = requests.get(f"{API}/auth/verify", headers=headers_soft, timeout=5)
        if r.status_code != 200:
            # Token invalid → clear it so login UI shows
            st.session_state.pop("token", None)
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
        # Backend might be temporarily down; do not clear token
        pass
    except Exception:
        # Any other error → clear token to be safe
        st.session_state.pop("token", None)


# ===================== LOGIN / SIGNUP (S1 TOGGLE) =====================
if "token" not in st.session_state:
    st.title("Welcome to TrustGuard AI")
    st.caption("Log in to your account")

    # --- Login Form ---
    email = st.text_input("Email address", key="login_email", placeholder="Enter your email")
    password = st.text_input("Password", type="password", key="login_password", placeholder="Enter your password")

    col_login = st.columns([1, 1, 2])
    with col_login[0]:
        login_clicked = st.button("Continue", key="login_btn", use_container_width=True)
    with col_login[1]:
        google_login_clicked = st.button("Continue with Google", key="google_login", use_container_width=True)

    # Toggle link for signup (S1)
    st.write("")
    col_toggle = st.columns([3, 1])
    with col_toggle[0]:
        st.text("Don't have an account?")
    with col_toggle[1]:
        if st.button("Sign up", key="show_signup_btn", use_container_width=True):
            st.session_state["show_signup"] = True

    st.divider()

    # ---- Handle Login ----
    if login_clicked:
        if email and password:
            try:
                r = requests.post(
                    f"{API}/auth/login",
                    data={"email": email, "password": password},
                    timeout=8,
                )
                if r.status_code == 200:
                    data = r.json()
                    token = data.get("access_token")
                    if token:
                        st.session_state["token"] = token
                        st.rerun()
                    else:
                        st.error("❌ Login response missing access_token")
                elif r.status_code == 401:
                    st.error("Invalid email or password")
                else:
                    try:
                        error_msg = r.json().get("detail", r.text)
                        st.error(f"❌ Login failed: {error_msg}")
                    except Exception:
                        st.error(f"❌ Login failed (Status {r.status_code}): {r.text}")
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to backend server. Please ensure it's running.")
            except requests.exceptions.Timeout:
                st.error("❌ Request timed out.")
            except Exception as e:
                st.error(f"❌ Error: {e}")
                st.code(traceback.format_exc())
        else:
            st.warning("Please enter both email and password")

    # ---- Handle Google OAuth ----
    if google_login_clicked:
        try:
            r = requests.get(f"{API}/auth/google/login", timeout=8)
            if r.status_code == 200:
                data = r.json()
                auth_url = data["auth_url"]
                st.session_state["oauth_state"] = data.get("state")
                st.markdown(
                    f"""
                    <script>
                        window.location.href = "{auth_url}";
                    </script>
                    """,
                    unsafe_allow_html=True,
                )
                st.info(f"Redirecting to Google... [Click here if not redirected]({auth_url})")
            else:
                st.error(f"Failed to start Google Login: {r.text}")
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to backend server. Please ensure it's running.")
        except Exception as e:
            st.error(f"❌ Error: {e}")

    # ---- OAuth Redirect Handling ----
    query_params = st.query_params

    if "oauth_error" in query_params:
        error_message = query_params["oauth_error"]
        st.error(f"⚠️ {error_message}")
        try:
            st.query_params.clear()
        except Exception:
            pass
        st.stop()

    if "oauth_success" in query_params and query_params.get("oauth_success") == "1":
        if "access_token" in query_params:
            st.session_state["token"] = query_params["access_token"]
            st.session_state.pop("oauth_state", None)
            try:
                st.query_params.clear()
            except Exception:
                pass
            st.rerun()

    if "code" in query_params:
        code = query_params["code"]
        state = query_params.get("state", st.session_state.get("oauth_state"))
        try:
            params = {"code": code}
            if state:
                params["state"] = state
            r = requests.get(f"{API}/auth/google/callback", params=params, timeout=10, allow_redirects=True)
            # In some setups backend returns token JSON directly
            if r.status_code == 200:
                try:
                    data = r.json()
                    token = data.get("access_token")
                    if token:
                        st.session_state["token"] = token
                        st.session_state.pop("oauth_state", None)
                        try:
                            st.query_params.clear()
                        except Exception:
                            pass
                        st.rerun()
                except Exception:
                    # If backend redirected, oauth_success path above will handle it
                    pass
        except Exception as e:
            st.error(f"❌ Error completing Google OAuth: {e}")

    # ---- Signup (S1 toggle) ----
    if st.session_state.get("show_signup", False):
        st.subheader("Create Account")
        signup_email = st.text_input("Email", key="signup_email", placeholder="you@example.com")
        signup_password = st.text_input("Password", type="password", key="signup_password")
        confirm_password = st.text_input("Confirm Password", type="password", key="confirm_password")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Sign Up", key="signup_btn", use_container_width=True):
                if not signup_email or not signup_password or not confirm_password:
                    st.warning("Please fill in all fields")
                elif signup_password != confirm_password:
                    st.error("Passwords do not match")
                else:
                    try:
                        r = requests.post(
                            f"{API}/auth/signup",
                            data={"email": signup_email, "password": signup_password},
                            timeout=10,
                        )
                        if r.status_code == 200:
                            st.success("Account created successfully! Please log in.")
                            st.session_state["show_signup"] = False
                            st.rerun()
                        else:
                            st.error(r.text)
                    except requests.exceptions.ConnectionError:
                        st.error("❌ Cannot connect to backend server.")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
        with c2:
            if st.button("Back to Login", key="back_login", use_container_width=True):
                st.session_state["show_signup"] = False
                st.rerun()

    st.stop()  # Do not render app content when not logged in


# ===================== AUTH VERIFY (HARD) =====================
headers = {"Authorization": f"Bearer {st.session_state['token']}"}
try:
    r = requests.get(f"{API}/auth/verify", headers=headers, timeout=5)
    if r.status_code != 200:
        raise RuntimeError("Invalid token")
except Exception:
    # Don't force logout immediately; allow user to try actions that may refresh token later
    pass


# ===================== SIDEBAR =====================
with st.sidebar:
    st.header("Account")
    try:
        me = requests.get(f"{API}/auth/me", headers=headers, timeout=8)
        if me is not None and me.status_code == 200:
            user_info = me.json()
            st.write(f"**Email:** {user_info.get('email', 'N/A')}")
            st.write(f"**Provider:** {user_info.get('auth_provider', 'N/A')}")
        else:
            st.warning("⚠️ Could not fetch profile info")
    except requests.exceptions.ConnectionError:
        st.warning("⚠️ Backend server not available")

    if st.button("Logout", use_container_width=True):
        try:
            requests.post(f"{API}/auth/logout", headers=headers, timeout=5)
        except Exception:
            pass
        st.session_state.pop("token", None)
        st.rerun()


# ===================== MAIN TABS =====================
tab1, tab2 = st.tabs(["Review Processing", "Previous Uploads"])

# -----------------------------------------------------
# TAB 1: Review Processing
# -----------------------------------------------------
with tab1:
    st.header("Upload CSV for Review Processing")
    st.caption("Upload your CSV file to analyze reviews for fake detection.")

    uploaded = st.file_uploader(
        "Upload CSV here",
        type=["csv"],
        help="Drag and drop your CSV file or click to browse. Limit 200MB per file.",
    )
    mapping = st.text_area(
        "Optional mapping JSON",
        placeholder='{"review_text": "text", "review_id": "id", "timestamp": "date"}',
        help="Optional JSON mapping for column names",
    )

    if st.button("Process CSV", use_container_width=True):
        if not uploaded:
            st.warning("Upload a CSV first.")
        else:
            files = {"file": ("reviews.csv", uploaded.getvalue(), "text/csv")}
            data = {} if mapping.strip() == "" else {"mapping": mapping}

            with st.spinner("Processing..."):
                resp = post_with_errors(f"{API}/process_reviews", files=files, data=data, headers=headers)

            if resp is not None and resp.status_code == 200:
                payload = resp.json()
                st.session_state["results_df"] = pd.DataFrame(payload.get("results", []))
                st.session_state["threshold"] = float(payload.get("threshold", 0.6))
                st.success("Reviews processed successfully!")
            elif resp is not None:
                st.error(resp.text)

    # ----- RESULTS VIEW -----
    if "results_df" in st.session_state:
        df = st.session_state["results_df"].copy()
        threshold = float(st.session_state.get("threshold", 0.6))
        st.subheader(f"Results Table  |  Current Threshold: `{threshold:.3f}`")

        preferred_cols = [c for c in ["review_id", "text", "fake_prob", "label", "action"] if c in df.columns]
        if preferred_cols:
            df = df[preferred_cols]

        def color_row(row):
            try:
                prob = float(row.get("fake_prob", 0.0))
            except Exception:
                prob = 0.0

            if row.get("label") == "fake":
                color = "red"
            elif abs(prob - threshold) < 0.05:
                color = "orange"
            else:
                color = "green"
            return [f"color: {color}" for _ in row]

        st.dataframe(df.style.apply(color_row, axis=1), use_container_width=True)

        if "label" in df.columns:
            st.download_button(
                "Download Fake Reviews CSV",
                df[df.label == "fake"].to_csv(index=False),
                "fake_reviews.csv",
            )
            st.download_button(
                "Download Genuine Reviews CSV",
                df[df.label == "genuine"].to_csv(index=False),
                "genuine_reviews.csv",
            )

        st.markdown("---")
        st.subheader("Explain a Review")

        smart = st.text_input("Enter Review ID OR Paste Review Text", key="explain_query_input")

        def find_row(q: str):
            q = (q or "").strip()
            if not q:
                return None
            if "review_id" in df.columns:
                m = df[df["review_id"].astype(str) == q]
                if len(m) > 0:
                    return m.iloc[0]
            if "text" in df.columns:
                # exact text match
                m = df[df["text"].astype(str) == q]
                if len(m) > 0:
                    return m.iloc[0]
                # contains
                m = df[df["text"].astype(str).str.contains(q, case=False, na=False)]
                if len(m) > 0:
                    return m.iloc[0]
            return None

        # ---- Explain Button ----
        if st.button("Explain This Review", key="explain_btn", use_container_width=True):
            query = (smart or "").strip()
            row = find_row(query)

            # Case 1: Found in current table -> use /explain/{id}
            if row is not None and "review_id" in row:
                rid = str(row["review_id"])
                resp = get_with_errors(f"{API}/explain/{rid}", headers=headers)
                if resp is not None and resp.status_code == 200:
                    data = resp.json()
                    explanation = data.get("explanation_text", "")
                    susp_words = data.get("suspicious_words", [])
                    full_text = data.get("text", row.get("text", ""))

                    st.session_state["last_explained"] = rid

                    st.markdown("### Review Content (highlighted)")
                    highlighted = highlight_suspicious(full_text, susp_words)
                    st.markdown(highlighted, unsafe_allow_html=True)

                    st.markdown("### Model Prediction")
                    try:
                        fp = float(data.get("fake_prob", row.get("fake_prob", 0.0)))
                    except Exception:
                        fp = 0.0
                    lb = data.get("label", row.get("label", "unknown"))
                    st.write(f"Label: **{lb}** | Fake Probability `{fp:.3f}` | Threshold `{threshold:.3f}`")

                    st.markdown("### Explanation")
                    st.write(explanation)
                elif resp is not None:
                    st.error(resp.text)

            # Case 2: Not found in table -> treat as free text
            else:
                if len(query) < 6:
                    st.warning("Please paste a longer review text (at least a few words), or enter a valid Review ID.")
                else:
                    with st.spinner("Analyzing free text..."):
                        resp = post_with_errors(f"{API}/explain_free_text", data={"text": query}, headers=headers)

                    if resp is not None and resp.status_code == 200:
                        data = resp.json()
                        explanation = data.get("explanation_text", "")
                        susp_words = data.get("suspicious_words", [])
                        full_text = data.get("text", query)

                        # Mark as free-text (no validation)
                        st.session_state["last_explained"] = None

                        st.markdown("### Review Content (highlighted)")
                        highlighted = highlight_suspicious(full_text, susp_words)
                        st.markdown(highlighted, unsafe_allow_html=True)

                        st.markdown("### Model Prediction")
                        try:
                            fp = float(data.get("fake_prob", 0.0))
                            th = float(data.get("threshold", threshold))
                        except Exception:
                            fp, th = 0.0, threshold
                        st.write(f"Label: **{data.get('label', 'unknown')}** | Fake Probability `{fp:.3f}`  |  Threshold `{th:.3f}`")

                        st.markdown("### Explanation")
                        st.write(explanation)

                        st.info("Note: Free-text explanation is not stored and cannot be validated.")
                    elif resp is not None:
                        st.error(resp.text)

        # ---- VALIDATION SECTION (only if table-based explanation) ----
        if st.session_state.get("last_explained"):
            rid = st.session_state["last_explained"]
            st.markdown("---")
            st.subheader("Human Validation")

            col1, col2 = st.columns(2)

            with col1:
                if st.button("✅ Model is Correct", key=f"correct_final_{rid}", use_container_width=True):
                    fb = post_with_errors(
                        f"{API}/feedback",
                        data={"review_id": rid, "correct_label": "same"},
                        headers=headers,
                    )
                    if fb is not None and fb.status_code == 200:
                        body = fb.json()
                        st.success("Feedback Saved ✅")
                        if "new_threshold" in body:
                            st.info(f"Threshold updated to: {float(body['new_threshold']):.3f}")

            with col2:
                correct = st.selectbox(
                    "If incorrect, what should it be?",
                    ["fake", "genuine"],
                    key=f"final_select_label_{rid}",
                )
                if st.button("Submit Correction", key=f"final_submit_corr_{rid}", use_container_width=True):
                    fb = post_with_errors(
                        f"{API}/feedback",
                        data={"review_id": rid, "correct_label": correct},
                        headers=headers,
                    )
                    if fb is not None and fb.status_code == 200:
                        body = fb.json()
                        st.success("Correction Saved ✅")
                        if "new_threshold" in body:
                            st.info(f"Threshold updated to: {float(body['new_threshold']):.3f}")


# -----------------------------------------------------
# TAB 2: Previous Uploads
# -----------------------------------------------------
with tab2:
    st.header("Previous Uploads & Results")
    st.caption("View your previously processed CSV files and their results.")

    uploads_resp = get_with_errors(f"{API}/user/uploads", headers=headers, timeout=10)
    if uploads_resp is not None:
        if uploads_resp.status_code == 200:
            uploads_data = uploads_resp.json()
            uploads = uploads_data.get("uploads", [])

            if uploads:
                st.subheader(f"Found {len(uploads)} previous upload(s)")

                # Display newest first
                for idx, upload in enumerate(uploads):
                    upload_id = upload.get("upload_id")
                    up_date = upload.get("upload_date", "Unknown date")
                    count = upload.get("review_count", 0)
                    used_threshold = upload.get("threshold", "N/A")

                    with st.expander(f"📄 Upload #{len(uploads) - idx} - {up_date} ({count} reviews)"):
                        st.write(f"**Upload Date:** {up_date}")
                        st.write(f"**Total Reviews:** {count}")
                        st.write(f"**Threshold Used:** {used_threshold}")

                        # Stats
                        stats = upload.get("statistics")
                        if stats:
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Fake Reviews", stats.get("fake_count", 0))
                            with col2:
                                st.metric("Genuine Reviews", stats.get("genuine_count", 0))
                            with col3:
                                try:
                                    st.metric("Avg Fake Prob", f"{float(stats.get('avg_fake_prob', 0)):.3f}")
                                except Exception:
                                    st.metric("Avg Fake Prob", "0.000")
                            with col4:
                                st.metric("AutoFlagged", stats.get("autoflag_count", 0))

                        # Keys for session storage
                        results_key = f"loaded_results_{upload_id}"
                        thr_key = f"threshold_{upload_id}"
                        btn_key = f"load_results_btn_{upload_id}_{idx}"

                        # If already loaded, show table
                        if results_key in st.session_state and isinstance(st.session_state[results_key], list):
                            results_list = st.session_state[results_key]
                            st.success(f"✅ Results loaded! Showing {len(results_list)} reviews below.")
                            st.markdown("---")
                            st.subheader("Results Table")

                            df_u = pd.DataFrame(results_list)
                            preferred_cols_u = [c for c in ["review_id", "text", "fake_prob", "label", "action"] if c in df_u.columns]
                            if preferred_cols_u:
                                df_u = df_u[preferred_cols_u]

                            upload_threshold = float(st.session_state.get(thr_key, upload.get("threshold", 0.6)))

                            def color_row_u(row):
                                try:
                                    prob = float(row.get("fake_prob", 0.0))
                                except Exception:
                                    prob = 0.0

                                if row.get("label") == "fake":
                                    color = "red"
                                elif abs(prob - upload_threshold) < 0.05:
                                    color = "orange"
                                else:
                                    color = "green"
                                return [f"color: {color}" for _ in row]

                            st.dataframe(df_u.style.apply(color_row_u, axis=1), use_container_width=True)

                            if "label" in df_u.columns:
                                st.download_button(
                                    "Download Fake Reviews CSV",
                                    df_u[df_u.label == "fake"].to_csv(index=False),
                                    f"fake_reviews_{upload_id}.csv",
                                    key=f"dl_fake_{upload_id}",
                                )
                                st.download_button(
                                    "Download Genuine Reviews CSV",
                                    df_u[df_u.label == "genuine"].to_csv(index=False),
                                    f"genuine_reviews_{upload_id}.csv",
                                    key=f"dl_gen_{upload_id}",
                                )

                        # Load button
                        if st.button("Load Results", key=btn_key, use_container_width=True):
                            if not upload_id:
                                st.error("Upload ID not found.")
                            else:
                                with st.spinner("Loading results..."):
                                    results_resp = get_with_errors(
                                        f"{API}/user/uploads/{upload_id}/results",
                                        headers=headers,
                                        timeout=15,
                                    )
                                if results_resp is not None and results_resp.status_code == 200:
                                    results_data = results_resp.json()
                                    results = results_data.get("results", [])
                                    st.session_state[results_key] = results or []
                                    st.session_state[thr_key] = float(results_data.get("threshold", upload.get("threshold", 0.6)))
                                    st.success(f"✅ Loaded {len(results)} reviews!")
                                    st.rerun()
                                elif results_resp is not None:
                                    try:
                                        st.error(f"Failed to load results: {results_resp.json()}")
                                    except Exception:
                                        st.error(f"Failed to load results (Status {results_resp.status_code}): {results_resp.text}")
            else:
                st.info("No previous uploads found. Upload a CSV file in the 'Review Processing' tab to get started!")
        else:
            st.error(f"Failed to load uploads: {uploads_resp.text}")
