from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from datetime import datetime, timedelta
from dotenv import load_dotenv
from urllib.parse import urlencode, quote
from passlib.hash import bcrypt
from google import genai
import requests as pyreq

import pandas as pd
import numpy as np
import json
import re
import joblib
import jwt
import os

# ---------- Load .env ----------
load_dotenv()

# ---------- Config ----------
SECRET_KEY = os.getenv("SECRET_KEY", "dev")
ALGO = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_MIN = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "120"))

THRESHOLD_INIT = 0.60
WEIGHTS = dict(ml=0.55, text=0.15, burst=0.15, sim=0.15)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")
GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "http://127.0.0.1:8000/auth/google/callback")
STREAMLIT_URL = os.getenv("STREAMLIT_URL", "http://localhost:8501")

# ---------- DB (SQLAlchemy models/session) ----------
from backend.models import (
    SessionLocal, User, 
    ProcessedReview, Explanation, Feedback, SystemThreshold, init_db
)
import uuid
from sqlalchemy.orm import Session as DBSession
from sqlalchemy import and_
import time

# ---------- Security / JWT ----------
security = HTTPBearer()

# ---------- FastAPI app ----------
app = FastAPI(title="TrustGuard AI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

def create_token(sub: str):
    payload = {"sub": sub, "exp": datetime.utcnow() + timedelta(minutes=ACCESS_MIN)}
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGO)

def require_auth(token: HTTPAuthorizationCredentials = Depends(security)) -> str:
    try:
        return jwt.decode(token.credentials, SECRET_KEY, algorithms=[ALGO])["sub"]
    except Exception:
        raise HTTPException(401, "Invalid/expired token")

def hash_pw(p: str) -> str:
    p = p[:72]  # bcrypt max limit protect
    return bcrypt.hash(p)

def verify_pw(p: str, h: str) -> bool:
    return bcrypt.verify(p[:72], h)

# ---------- Load ML Artifacts ----------
MODEL = joblib.load("backend/artifacts/model.pkl")
VEC = joblib.load("backend/artifacts/vectorizer.pkl")

# ---------- Initialize DB ----------
init_db()

# ---------- Helper Functions for DB ----------
def get_current_threshold(db: DBSession) -> float:
    """Get current system threshold from database"""
    threshold = db.query(SystemThreshold).order_by(SystemThreshold.updated_at.desc()).first()
    if threshold:
        return threshold.threshold_value
    # Initialize if not exists
    new_threshold = SystemThreshold(threshold_value=THRESHOLD_INIT, reason="Initial threshold")
    db.add(new_threshold)
    db.commit()
    return THRESHOLD_INIT

def update_threshold(db: DBSession, new_value: float, user_id: int, reason: str = None):
    """Update system threshold in database"""
    threshold = SystemThreshold(
        threshold_value=new_value,
        updated_by_user_id=user_id,
        reason=reason or "Threshold updated"
    )
    db.add(threshold)
    db.commit()

def get_user_by_email(db: DBSession, email: str):
    """Get user by email"""
    return db.query(User).filter(User.email == email).first()

# In-memory OAuth state storage (simple approach to avoid database locks)
_oauth_states = {}  # {state_token: {"expires_at": timestamp, "used": False}}

def _cleanup_expired_oauth_states():
    """Remove expired OAuth states from memory"""
    current_time = time.time()
    expired_states = [state for state, data in _oauth_states.items() if data["expires_at"] < current_time]
    for state in expired_states:
        _oauth_states.pop(state, None)

def db_operation_with_retry(db: DBSession, operation, max_retries=3, retry_delay=0.1):
    """Execute database operation with retry logic to handle locks"""
    for attempt in range(max_retries):
        try:
            result = operation()
            db.commit()
            return result
        except Exception as e:
            db.rollback()
            if attempt < max_retries - 1:
                time.sleep(retry_delay * (attempt + 1))
                continue
            else:
                raise

# ---------- Heuristics / Utils ----------
GENERIC = [
    "best product", "life changing", "must buy", "five stars", "worth every penny",
    "highly recommend", "amazing product", "awesome", "great quality", "works perfectly"
]

def clean_basic(t: str) -> str:
    if not isinstance(t, str):
        return ""
    t = t.lower()
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"[^a-z0-9'\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def score_generic(text: str) -> float:
    if not text:
        return 0.0
    t = text.lower()
    hits = sum(1 for p in GENERIC if p in t)
    return min(1.0, hits / 3.0)

def similarity_scores(X) -> np.ndarray:
    # TF-IDF is L2-normalized by default; dot product approximates cosine similarity
    sims = (X * X.T).toarray()
    np.fill_diagonal(sims, 0.0)
    return np.clip(sims.max(axis=1), 0, 1)

def burst_scores(ts_series: pd.Series) -> np.ndarray:
    try:
        ts = pd.to_datetime(ts_series, errors="coerce").astype("int64") // 10**9
        arr = np.sort(np.nan_to_num(ts.values, nan=0))
        out = np.zeros(len(arr))
        win = 10 * 60  # 10 minutes
        for i, t in enumerate(arr):
            left = np.searchsorted(arr, t - win, "left")
            right = np.searchsorted(arr, t + win, "right")
            count = right - left
            out[i] = min(1.0, (count - 1) / 20.0)
        return out
    except Exception:
        return np.zeros(len(ts_series))

# ---------- Suspicious-token attribution (LR + TF-IDF) ----------
def suspicious_tokens_from_lr(clean_text: str, top_k: int = 5):
    """
    Returns list of top-k tokens (uni/bi-grams) that push towards FAKE label,
    based on LogisticRegression coefficients and TF-IDF features.
    """
    try:
        Xv = VEC.transform([clean_text])
        coefs = getattr(MODEL, "coef_", None)
        if coefs is None:
            return []
        coefs = coefs[0]  # binary classifier
        feats = VEC.get_feature_names_out()
        # per-feature contribution ≈ tfidf_value * coef
        contrib = Xv.toarray()[0] * coefs
        # we only care about positive (towards "fake") contributions
        pos_idx = np.where(contrib > 0)[0]
        if pos_idx.size == 0:
            return []
        # sort by contribution desc
        top = pos_idx[np.argsort(contrib[pos_idx])][::-1][:top_k]
        tokens = [feats[i] for i in top]
        # longest-first to avoid overlap when highlighting
        tokens = sorted(tokens, key=lambda s: len(s), reverse=True)
        return tokens
    except Exception:
        return []

# ---------- Gemini client ----------
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# ---------- Health ----------
@app.get("/health")
def health():
    return {"ok": True}

# ---------- Local Auth (DB-backed) ----------
@app.post("/auth/signup")
def signup(email: str = Form(...), password: str = Form(...)):
    """Signup with retry logic to handle database locks"""
    max_retries = 5
    retry_delay = 0.2
    
    for attempt in range(max_retries):
        db = SessionLocal()
        try:
            # Check if user exists
            try:
                if get_user_by_email(db, email):
                    raise HTTPException(400, "Email already exists")
            except HTTPException:
                raise
            except Exception as e:
                if "locked" in str(e).lower() and attempt < max_retries - 1:
                    db.close()
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                raise
            
            # Create user
            u = User(email=email, password_hash=hash_pw(password), auth_provider="local")
            db.add(u)
            try:
                db.commit()
                return {"ok": True}
            except Exception as e:
                if "locked" in str(e).lower() and attempt < max_retries - 1:
                    db.rollback()
                    db.close()
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                raise
        except HTTPException:
            raise
        except Exception as e:
            if attempt < max_retries - 1:
                try:
                    db.rollback()
                except:
                    pass
                db.close()
                time.sleep(retry_delay * (attempt + 1))
                continue
            else:
                raise HTTPException(500, f"Database error: {str(e)}")
        finally:
            if db:
                try:
                    db.close()
                except:
                    pass
    
    raise HTTPException(500, "Failed to complete signup after multiple retries")

@app.post("/auth/login")
def login(email: str = Form(...), password: str = Form(...)):
    """Login with retry logic to handle database locks"""
    max_retries = 5
    retry_delay = 0.2
    
    for attempt in range(max_retries):
        db = SessionLocal()
        try:
            # Get user with retry on database lock
            u = None
            try:
                u = get_user_by_email(db, email)
            except Exception as e:
                if "locked" in str(e).lower() and attempt < max_retries - 1:
                    db.close()
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                raise
            
            if not u or not verify_pw(password, u.password_hash):
                raise HTTPException(401, "Invalid credentials")
            
            # Update last login with retry logic
            try:
                u.last_login = datetime.utcnow()
                db.commit()
            except Exception as e:
                if "locked" in str(e).lower() and attempt < max_retries - 1:
                    db.rollback()
                    db.close()
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                raise
            
            # Create JWT token (no session storage needed)
            jwt_token = create_token(email)
            
            return {
                "access_token": jwt_token,
                "token_type": "bearer"
            }
        except HTTPException:
            # Don't retry on HTTP exceptions (like invalid credentials)
            raise
        except Exception as e:
            if attempt < max_retries - 1:
                try:
                    db.rollback()
                except:
                    pass
                db.close()
                time.sleep(retry_delay * (attempt + 1))
                continue
            else:
                # Last attempt failed, return error
                raise HTTPException(500, f"Database error: {str(e)}")
        finally:
            if db:
                try:
                    db.close()
                except:
                    pass
    
    raise HTTPException(500, "Failed to complete login after multiple retries")

@app.get("/auth/me")
def auth_me(sub: str = Depends(require_auth)):
    db = SessionLocal()
    try:
        user = get_user_by_email(db, sub)
        if not user:
            raise HTTPException(404, "User not found")
        return {
            "email": user.email,
            "auth_provider": user.auth_provider,
            "created_at": user.created_at.isoformat() if user.created_at else None,
            "last_login": user.last_login.isoformat() if user.last_login else None
        }
    finally:
        db.close()

@app.post("/auth/logout")
def logout(sub: str = Depends(require_auth)):
    """Logout (JWT tokens are stateless, so this is just for API consistency)"""
    # JWT tokens are stateless, so logout is handled client-side by removing the token
    # No database operations needed
    return {"ok": True, "message": "Logged out successfully"}

# ---------- Google OAuth (simplified with in-memory state) ----------
@app.get("/auth/google/login")
def google_login():
    """Generate OAuth state and return auth URL"""
    # Clean up expired states
    _cleanup_expired_oauth_states()
    
    # Create state token for CSRF protection (store in memory to avoid DB locks)
    state_token = str(uuid.uuid4())
    expires_at = time.time() + 600  # OAuth state expires in 10 minutes
    
    _oauth_states[state_token] = {
        "expires_at": expires_at,
        "used": False
    }
    
    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": GOOGLE_REDIRECT_URI,
        "response_type": "code",
        "scope": "email profile openid",
        "access_type": "offline",
        "prompt": "consent",
        "state": state_token,  # Include state for CSRF protection
    }
    url = "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params)
    return {"auth_url": url, "state": state_token}

@app.get("/auth/google/callback")
def google_callback(code: str = None, error: str = None, state: str = None):
    """Handle OAuth callback with state verification"""
    # Handle OAuth errors (e.g., user cancelled)
    if error:
        # User cancelled or denied access - redirect back to login page
        error_message = "Login cancelled" if error == "access_denied" else f"OAuth error: {error}"
        redirect_url = f"{STREAMLIT_URL}?oauth_error={quote(error_message)}"
        return RedirectResponse(url=redirect_url, status_code=302)
    
    # If no code provided, redirect to login with error
    if not code:
        redirect_url = f"{STREAMLIT_URL}?oauth_error={quote('Authorization code not provided')}"
        return RedirectResponse(url=redirect_url, status_code=302)
    
    db = SessionLocal()
    try:
        # Clean up expired states
        _cleanup_expired_oauth_states()
        
        # Verify state token (from in-memory storage)
        if state:
            state_data = _oauth_states.get(state)
            if not state_data:
                # Invalid state - redirect to login
                redirect_url = f"{STREAMLIT_URL}?oauth_error={quote('Invalid or expired OAuth state')}"
                return RedirectResponse(url=redirect_url, status_code=302)
            if state_data["used"]:
                redirect_url = f"{STREAMLIT_URL}?oauth_error={quote('OAuth state already used')}"
                return RedirectResponse(url=redirect_url, status_code=302)
            if state_data["expires_at"] < time.time():
                _oauth_states.pop(state, None)
                redirect_url = f"{STREAMLIT_URL}?oauth_error={quote('OAuth state expired')}"
                return RedirectResponse(url=redirect_url, status_code=302)
            # Mark as used
            state_data["used"] = True
        
        # Exchange code for token
        token_url = "https://oauth2.googleapis.com/token"
        data = {
            "client_id": GOOGLE_CLIENT_ID,
            "client_secret": GOOGLE_CLIENT_SECRET,
            "code": code,
            "grant_type": "authorization_code",
            "redirect_uri": GOOGLE_REDIRECT_URI,
        }
        r = pyreq.post(token_url, data=data)
        if r.status_code != 200:
            # Token exchange failed - redirect to login
            redirect_url = f"{STREAMLIT_URL}?oauth_error={quote('OAuth token exchange failed')}"
            return RedirectResponse(url=redirect_url, status_code=302)
        
        token_data = r.json()
        access_token = token_data.get("access_token")
        if not access_token:
            redirect_url = f"{STREAMLIT_URL}?oauth_error={quote('OAuth failed at token exchange')}"
            return RedirectResponse(url=redirect_url, status_code=302)

        # Get user info from Google
        user_info = pyreq.get(
            "https://www.googleapis.com/oauth2/v3/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
        ).json()

        email = user_info.get("email")
        if not email:
            redirect_url = f"{STREAMLIT_URL}?oauth_error={quote('Email not available from Google OAuth')}"
            return RedirectResponse(url=redirect_url, status_code=302)

        # Get or create user (with retry logic to handle database locks)
        max_retries = 3
        retry_delay = 0.1
        u = None
        for attempt in range(max_retries):
            try:
                u = get_user_by_email(db, email)
                if not u:
                    u = User(
                        email=email,
                        password_hash="google_oauth_user",
                        auth_provider="google",
                        last_login=datetime.utcnow()
                    )
                    db.add(u)
                    db.commit()
                else:
                    u.last_login = datetime.utcnow()
                    db.commit()
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    db.rollback()
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                else:
                    raise HTTPException(500, f"Database error: {str(e)}")

        # Create JWT token (no session storage)
        jwt_token = create_token(email)
        
        # Redirect to Streamlit with token in URL params for automatic login
        redirect_url = f"{STREAMLIT_URL}?oauth_success=1&access_token={quote(jwt_token)}&email={quote(email)}"
        return RedirectResponse(url=redirect_url, status_code=302)
    finally:
        db.close()

@app.get("/auth/verify")
def verify_token(sub: str = Depends(require_auth)):
    return {"ok": True}


# ---------- Bulk Process ----------
@app.post("/process_reviews")
def process_reviews(
    file: UploadFile = File(...),
    mapping: str | None = Form(None),
    sub: str = Depends(require_auth),
):
    db = SessionLocal()
    try:
        user = get_user_by_email(db, sub)
        if not user:
            raise HTTPException(404, "User not found")
        
        raw = file.file.read()
        df = pd.read_csv(pd.io.common.BytesIO(raw))

        # column mapping / auto-detect
        m = json.loads(mapping) if mapping else {}
        text_col = m.get("review_text") or next(
            (c for c in ["text_", "reviewText", "review_text", "text", "content", "review"] if c in df.columns),
            None,
        )
        id_col = m.get("review_id") or next(
            (c for c in ["review_id", "id", "reviewId", "user_id"] if c in df.columns),
            None,
        )
        time_col = m.get("timestamp") or next(
            (c for c in ["date", "timestamp", "time", "created_at"] if c in df.columns),
            None,
        )

        if not text_col:
            raise HTTPException(400, "No review text column found. Provide mapping JSON.")

        df["__rid__"] = df[id_col] if id_col in df else range(len(df))
        df["__txt__"] = df[text_col].astype(str)
        df["__clean__"] = df["__txt__"].map(clean_basic)

        # ML prob
        X = VEC.transform(df["__clean__"])
        p_ml = MODEL.predict_proba(X)[:, 1]

        # Heuristics
        h_txt = df["__clean__"].map(score_generic).to_numpy()
        h_sim = similarity_scores(X)
        h_bst = burst_scores(df[time_col]) if time_col in df else np.zeros(len(df))

        # Fusion
        fake_prob = WEIGHTS["ml"] * p_ml + WEIGHTS["text"] * h_txt + WEIGHTS["burst"] * h_bst + WEIGHTS["sim"] * h_sim
        thr = get_current_threshold(db)
        labels = np.where(fake_prob >= thr, "fake", "genuine")

        # Actions
        actions = []
        for fp, b, s in zip(fake_prob, h_bst, h_sim):
            if fp >= thr + 0.10 and (b >= 0.7 or s >= 0.7):
                actions.append("AutoFlag")
            elif abs(fp - thr) < 0.05:
                actions.append("Escalate")
            elif fp >= thr:
                actions.append("Downrank")
            else:
                actions.append("Pass")

        # Results & evidence - store in database
        results = []
        processed_reviews = []
        for i,(rid,fp,lab,act,ml,tx,bu,si) in enumerate(
            zip(df["__rid__"], fake_prob, labels, actions, p_ml, h_txt, h_bst, h_sim)
        ):
            review_id_str = str(rid)
            signals_data = {"ml": float(ml), "text": float(tx), "burst": float(bu), "sim": float(si)}
            
            # Store in database
            processed_review = ProcessedReview(
                user_id=user.id,
                review_id=review_id_str,
                text=df["__txt__"].iloc[i],
                fake_prob=float(fp),
                label=lab,
                action=act,
                signals=signals_data,
                threshold=float(thr)
            )
            processed_reviews.append(processed_review)

            # --- This is what streamlit reads ---
            results.append({
                "review_id": review_id_str,
                "text": df["__txt__"].iloc[i],
                "fake_prob": float(fp),
                "label": lab,
                "action": act
            })
        
        # Batch add all reviews and commit with retry logic
        def batch_commit():
            db.add_all(processed_reviews)
        
        db_operation_with_retry(db, batch_commit)
        return {"results": results, "threshold": thr}
    finally:
        db.close()

# ---------- Explanation ----------
@app.get("/explain/{review_id}")
def explain(review_id: str, sub: str = Depends(require_auth)):
    db = SessionLocal()
    try:
        user = get_user_by_email(db, sub)
        if not user:
            raise HTTPException(404, "User not found")
        
        processed_review = db.query(ProcessedReview).filter(
            and_(
                ProcessedReview.review_id == review_id,
                ProcessedReview.user_id == user.id
            )
        ).order_by(ProcessedReview.created_at.desc()).first()
        
        if not processed_review:
            raise HTTPException(404, "Review not found")
        
        existing_explanation = db.query(Explanation).filter(
            Explanation.review_id == review_id
        ).first()
        
        signals = processed_review.signals or {}
        fp = processed_review.fake_prob
        label = processed_review.label
        original_text = processed_review.text
        cleaned = clean_basic(original_text)

        # --- suspicious words tokens (IMPORTANT NEW FEATURE) ---
        susp_tokens = suspicious_tokens_from_lr(cleaned, top_k=5)

        # fallback
        def fallback_exp():
            bullets = []
            if signals.get("sim", 0) > 0.8:
                bullets.append("- Review text is highly similar to multiple other reviews")
            if signals.get("ml", 0) > 0.8:
                bullets.append("- ML model strongly predicts manipulation patterns")
            if signals.get("burst", 0) > 0.5:
                bullets.append("- Review timing indicates burst posting behavior")
            if not bullets:
                bullets.append("- No extreme red flags but classification including text patterns led to prediction")
            verdict = f"**Final Verdict:** This review appears **{label.upper()}** with probability `{round(fp,3)}`"
            return "\n".join(bullets) + "\n\n" + verdict

        if existing_explanation:
            return {
                "review_id": review_id,
                "explanation_text": existing_explanation.explanation_text,
                "text": original_text,
                "fake_prob": float(fp),
                "label": label,
                "suspicious_words": susp_tokens
            }

        # gemini or fallback
        if not client:
            explanation_text = fallback_exp()
        else:
            ev = {
                "review_id": review_id,
                "text": original_text,
                "signals": signals,
                "threshold": processed_review.threshold,
                "fake_prob": fp,
                "label": label,
                "action": processed_review.action
            }
            
            prompt = f"""
You are an explainability assistant. Convert the following evidence to 3 short bullet points and a final verdict. 
DO NOT output raw JSON or raw numeric values. Use natural language.

Evidence:
{ev}
"""
            try:
                resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
                explanation_text = resp.text if hasattr(resp, "text") else fallback_exp()
            except:
                explanation_text = fallback_exp()
        
        explanation = Explanation(
            processed_review_id=processed_review.id,
            review_id=review_id,
            explanation_text=explanation_text
        )
        db.add(explanation)
        db.commit()
        
        return {
            "review_id": review_id,
            "explanation_text": explanation_text,
            "text": original_text,
            "fake_prob": float(fp),
            "label": label,
            "suspicious_words": susp_tokens
        }
    finally:
        db.close()

@app.get("/user/uploads/{upload_id}/results")
def get_upload_results(upload_id: str, sub: str = Depends(require_auth)):
    """Get detailed results for a specific upload batch"""
    db = SessionLocal()
    try:
        user = get_user_by_email(db, sub)
        if not user:
            raise HTTPException(404, "User not found")
        
        # Parse upload_id to get time range
        # Format: YYYYMMDD_HHMMSS
        try:
            if "_" not in upload_id:
                raise HTTPException(400, f"Invalid upload_id format: expected YYYYMMDD_HHMMSS, got {upload_id}")
            
            date_part, time_part = upload_id.split("_", 1)
            
            if len(date_part) != 8 or len(time_part) != 6:
                raise HTTPException(400, f"Invalid upload_id format: date should be 8 digits, time should be 6 digits. Got: {upload_id}")
            
            year = int(date_part[:4])
            month = int(date_part[4:6])
            day = int(date_part[6:8])
            hour = int(time_part[:2])
            minute = int(time_part[2:4])
            second = int(time_part[4:6])
            
            batch_start = datetime(year, month, day, hour, minute, second)
            # Use a wider time window (10 minutes) to account for processing time
            batch_end = batch_start + timedelta(minutes=10)
        except ValueError as e:
            raise HTTPException(400, f"Invalid upload_id format: {str(e)}. Upload ID: {upload_id}")
        except Exception as e:
            raise HTTPException(400, f"Error parsing upload_id: {str(e)}. Upload ID: {upload_id}")
        
        # Get all reviews in this time window
        reviews = db.query(ProcessedReview).filter(
            and_(
                ProcessedReview.user_id == user.id,
                ProcessedReview.created_at >= batch_start,
                ProcessedReview.created_at < batch_end
            )
        ).order_by(ProcessedReview.created_at.desc()).all()
        
        if not reviews:
            # Check if there are any reviews for this user at all
            user_reviews_count = db.query(ProcessedReview).filter(
                ProcessedReview.user_id == user.id
            ).count()
            
            if user_reviews_count == 0:
                raise HTTPException(404, "No reviews found for this user")
            else:
                # Provide more helpful error message
                raise HTTPException(
                    404, 
                    f"Upload not found. Time window: {batch_start} to {batch_end}. "
                    f"Upload ID: {upload_id}. User has {user_reviews_count} total reviews."
                )
        
        # Format results
        results = []
        for review in reviews:
            results.append({
                "review_id": review.review_id,
                "text": review.text,
                "fake_prob": float(review.fake_prob),
                "label": review.label,
                "action": review.action
            })
        
        # Get threshold (most common in this batch)
        thresholds = [r.threshold for r in reviews]
        threshold = max(set(thresholds), key=thresholds.count) if thresholds else 0.6
        
        return {
            "upload_id": upload_id,
            "results": results,
            "threshold": float(threshold),
            "total_reviews": len(results)
        }
    finally:
        db.close()

# ---------- List User Uploads ----------
@app.get("/user/uploads")
def list_user_uploads(sub: str = Depends(require_auth)):
    """Get list of all upload batches for the authenticated user"""
    db = SessionLocal()
    try:
        user = get_user_by_email(db, sub)
        if not user:
            raise HTTPException(404, "User not found")
        
        # Get all reviews for this user, ordered by created_at
        all_reviews = db.query(ProcessedReview).filter(
            ProcessedReview.user_id == user.id
        ).order_by(ProcessedReview.created_at.asc()).all()
        
        if not all_reviews:
            return {"uploads": []}
        
        # Group reviews by time windows (10-minute batches)
        # Round down to nearest 10-minute window for grouping
        uploads_dict = {}
        for review in all_reviews:
            review_time = review.created_at
            # Round down to nearest 10-minute window
            minutes = review_time.minute
            rounded_minutes = (minutes // 10) * 10
            rounded_time = review_time.replace(minute=rounded_minutes, second=0, microsecond=0)
            
            # Create upload_id from rounded timestamp (YYYYMMDD_HHMMSS)
            upload_id = rounded_time.strftime("%Y%m%d_%H%M%S")
            
            if upload_id not in uploads_dict:
                uploads_dict[upload_id] = {
                    "upload_id": upload_id,
                    "upload_date": rounded_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "review_count": 0,
                    "threshold": float(review.threshold),
                    "fake_count": 0,
                    "genuine_count": 0,
                    "autoflag_count": 0,
                    "total_fake_prob": 0.0,
                    "reviews": []
                }
            
            uploads_dict[upload_id]["review_count"] += 1
            uploads_dict[upload_id]["reviews"].append(review)
            
            if review.label == "fake":
                uploads_dict[upload_id]["fake_count"] += 1
            else:
                uploads_dict[upload_id]["genuine_count"] += 1
            
            if review.action == "AutoFlag":
                uploads_dict[upload_id]["autoflag_count"] += 1
            
            uploads_dict[upload_id]["total_fake_prob"] += float(review.fake_prob)
        
        # Format uploads list with statistics
        uploads_list = []
        for upload_id, data in sorted(uploads_dict.items(), key=lambda x: x[0], reverse=True):
            review_count = data["review_count"]
            avg_fake_prob = data["total_fake_prob"] / review_count if review_count > 0 else 0.0
            
            uploads_list.append({
                "upload_id": upload_id,
                "upload_date": data["upload_date"],
                "review_count": review_count,
                "threshold": data["threshold"],
                "statistics": {
                    "fake_count": data["fake_count"],
                    "genuine_count": data["genuine_count"],
                    "avg_fake_prob": avg_fake_prob,
                    "autoflag_count": data["autoflag_count"]
                }
            })
        
        return {"uploads": uploads_list}
    finally:
        db.close()

# ---------- Explain Free Text ----------
@app.post("/explain_free_text")
def explain_free_text(text: str = Form(...), sub: str = Depends(require_auth)):
    """Analyze and explain a free text review (not from database)"""
    db = SessionLocal()
    try:
        user = get_user_by_email(db, sub)
        if not user:
            raise HTTPException(404, "User not found")
        
        if not text or len(text.strip()) < 6:
            raise HTTPException(400, "Text must be at least 6 characters")
        
        cleaned = clean_basic(text)
        if not cleaned:
            raise HTTPException(400, "Text could not be processed")
        
        # Get current threshold
        threshold = get_current_threshold(db)
        
        # ML prediction
        X = VEC.transform([cleaned])
        p_ml = MODEL.predict_proba(X)[:, 1][0]
        
        # Heuristics
        h_txt = score_generic(cleaned)
        h_sim = similarity_scores(X)[0] if X.shape[0] > 0 else 0.0
        h_bst = 0.0  # No timestamp for free text
        
        # Fusion
        fake_prob = (
            WEIGHTS["ml"] * p_ml +
            WEIGHTS["text"] * h_txt +
            WEIGHTS["burst"] * h_bst +
            WEIGHTS["sim"] * h_sim
        )
        
        label = "fake" if fake_prob >= threshold else "genuine"
        
        # Determine action
        if fake_prob >= threshold + 0.10 and (h_bst >= 0.7 or h_sim >= 0.7):
            action = "AutoFlag"
        elif abs(fake_prob - threshold) < 0.05:
            action = "Escalate"
        elif fake_prob >= threshold:
            action = "Downrank"
        else:
            action = "Pass"
        
        signals = {
            "ml": float(p_ml),
            "text": float(h_txt),
            "burst": float(h_bst),
            "sim": float(h_sim)
        }
        
        # Get suspicious tokens
        susp_tokens = suspicious_tokens_from_lr(cleaned, top_k=5)
        
        # Generate explanation
        def fallback_exp():
            bullets = []
            if signals.get("sim", 0) > 0.8:
                bullets.append("- Review text is highly similar to multiple other reviews")
            if signals.get("ml", 0) > 0.8:
                bullets.append("- ML model strongly predicts manipulation patterns")
            if signals.get("burst", 0) > 0.5:
                bullets.append("- Review timing indicates burst posting behavior")
            if not bullets:
                bullets.append("- No extreme red flags but classification including text patterns led to prediction")
            verdict = f"**Final Verdict:** This review appears **{label.upper()}** with probability `{round(fake_prob,3)}`"
            return "\n".join(bullets) + "\n\n" + verdict
        
        if not client:
            explanation_text = fallback_exp()
        else:
            ev = {
                "text": text,
                "signals": signals,
                "threshold": threshold,
                "fake_prob": fake_prob,
                "label": label,
                "action": action
            }
            
            prompt = f"""
You are an explainability assistant. Convert the following evidence to 3 short bullet points and a final verdict. 
DO NOT output raw JSON or raw numeric values. Use natural language.

Evidence:
{ev}
"""
            try:
                resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
                explanation_text = resp.text if hasattr(resp, "text") else fallback_exp()
            except:
                explanation_text = fallback_exp()
        
        return {
            "review_id": None,  # No review_id for free text
            "explanation_text": explanation_text,
            "text": text,
            "fake_prob": float(fake_prob),
            "label": label,
            "suspicious_words": susp_tokens
        }
    finally:
        db.close()

# ---------- Feedback (reinforcement-style threshold tuning) ----------
@app.post("/feedback")
def feedback(
    review_id: str = Form(...),
    correct_label: str = Form(...),
    sub: str = Depends(require_auth),
):
    db = SessionLocal()
    try:
        user = get_user_by_email(db, sub)
        if not user:
            raise HTTPException(404, "User not found")
        
        # Get processed review from database
        processed_review = db.query(ProcessedReview).filter(
            and_(
                ProcessedReview.review_id == review_id,
                ProcessedReview.user_id == user.id
            )
        ).order_by(ProcessedReview.created_at.desc()).first()
        
        if not processed_review:
            raise HTTPException(404, "Review not found")

        predicted = processed_review.label
        thr = get_current_threshold(db)
        threshold_before = thr
        margin = abs(processed_review.fake_prob - thr)

        lr, mn, mx = 0.02, 0.40, 0.80

        if predicted != correct_label:
            # model was wrong
            if processed_review.fake_prob >= thr:
                thr = min(mx, thr + lr * (0.5 + margin))  # predicted fake but actually real
            else:
                thr = max(mn, thr - lr * (0.5 + margin))  # predicted real but actually fake
        else:
            # model was correct -> micro calibrate towards center
            center = 0.60
            thr = thr - np.sign(thr - center) * (lr * (0.5 + margin) / 2)

        new_threshold = float(thr)
        
        # Update threshold in database
        update_threshold(db, new_threshold, user.id, f"Feedback on review {review_id}")

        # Store feedback in database
        feedback = Feedback(
            user_id=user.id,
            processed_review_id=processed_review.id,
            review_id=review_id,
            model_prediction=predicted,
            correct_label=correct_label,
            fake_prob=processed_review.fake_prob,
            threshold_before=threshold_before,
            threshold_after=new_threshold
        )
        db.add(feedback)
        db.commit()

        return {"ok": True, "new_threshold": new_threshold}
    finally:
        db.close()
