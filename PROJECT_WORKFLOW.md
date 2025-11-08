# TrustGuard AI - Complete Project Workflow

## 📋 Project Overview
**TrustGuard AI** is a fake review detection system that uses machine learning, heuristics, and AI explanations to identify fraudulent reviews. It consists of a FastAPI backend and a Streamlit frontend.

---

## 🏗️ Project Structure

```
TrustGuardAI/
├── backend/
│   ├── main.py              # FastAPI backend server
│   ├── models.py            # SQLAlchemy database models
│   └── artifacts/
│       ├── model.pkl        # Trained ML model
│       └── vectorizer.pkl  # TF-IDF vectorizer
├── streamlit_app/
│   └── app.py              # Streamlit frontend UI
├── scripts/
│   ├── train.py            # ML model training script
│   └── data/
│       └── amazon_fake_reviews.csv
├── requirements.txt         # Python dependencies
└── trustguard.db          # SQLite database
    ├── trustguard.db       # Main database file
    ├── trustguard.db-shm   # Shared-memory file (WAL mode)
    └── trustguard.db-wal   # Write-Ahead Log file (WAL mode)
```

---

## 🔄 Complete Workflow - Step by Step

### **PHASE 1: Setup & Initialization**

#### Step 1.1: Environment Setup
1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   - Installs: FastAPI, Streamlit, SQLAlchemy, scikit-learn, pandas, etc.

2. **Create `.env` File** (if not exists)
   ```env
   SECRET_KEY=your-secret-key
   JWT_ALGORITHM=HS256
   ACCESS_TOKEN_EXPIRE_MINUTES=120
   DB_URL=sqlite:///trustguard.db
   GEMINI_API_KEY=your-gemini-api-key (optional)
   GEMINI_MODEL=gemini-2.5-flash
   GOOGLE_CLIENT_ID=your-google-client-id (optional)
   GOOGLE_CLIENT_SECRET=your-google-client-secret (optional)
   GOOGLE_REDIRECT_URI=http://127.0.0.1:8000/auth/google/callback
   STREAMLIT_URL=http://localhost:8501
   ```

#### Step 1.2: Train ML Model (First Time Only)
1. **Run Training Script**
   ```bash
   python scripts/train.py
   ```
   - Loads training data from `scripts/data/amazon_fake_reviews.csv`
   - Cleans text (lowercase, remove URLs, stopwords)
   - Trains Logistic Regression model with TF-IDF vectorization
   - Saves model to `backend/artifacts/model.pkl`
   - Saves vectorizer to `backend/artifacts/vectorizer.pkl`

#### Step 1.3: Initialize Database
1. **Database Auto-Initialization**
   - When `backend/main.py` runs, it calls `init_db()`
   - Creates all tables: `users`, `processed_reviews`, `explanations`, `feedbacks`, `system_thresholds`
   - Adds missing columns if needed (migration)
   - Uses SQLite in WAL (Write-Ahead Logging) mode for better concurrency

2. **Database Files (Required)**
   - `trustguard.db` - Main database file (REQUIRED)
   - `trustguard.db-shm` - Shared-memory file for WAL mode (REQUIRED when using WAL)
   - `trustguard.db-wal` - Write-Ahead Log file (REQUIRED when using WAL)
   - **Note**: All three files are required for proper database operation. Do NOT delete them manually.

---

### **PHASE 2: Start Services**

#### Step 2.1: Start Backend Server
```bash
cd backend
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```
- FastAPI server starts on `http://127.0.0.1:8000`
- Loads ML model and vectorizer from artifacts
- Initializes database connection
- Sets up CORS middleware

#### Step 2.2: Start Frontend (Streamlit)
```bash
cd streamlit_app
streamlit run app.py
```
- Streamlit app starts on `http://localhost:8501`
- Connects to backend API at `http://127.0.0.1:8000`

---

### **PHASE 3: User Authentication Flow**

#### Step 3.1: User Registration/Login
1. **User visits Streamlit app** → Sees login page
2. **Options:**
   - **Local Signup/Login:**
     - User enters email & password
     - Backend hashes password with bcrypt
     - Creates `User` record in database
     - Returns JWT token (valid for 120 minutes)
   
   - **Google OAuth Login:**
     - User clicks "Continue with Google"
     - Backend generates OAuth state token
     - Redirects to Google OAuth consent screen
     - Google redirects back with authorization code
     - Backend exchanges code for access token
     - Gets user email from Google
     - Creates/updates `User` record
     - Returns JWT token

3. **Token Storage:**
   - JWT token stored in Streamlit session state
   - Token sent in `Authorization: Bearer <token>` header for all API calls

#### Step 3.2: Token Verification
- Every protected endpoint validates JWT token
- Token contains user email (`sub` claim)
- Expires after configured minutes (default: 120)

---

### **PHASE 4: Review Processing Workflow**

#### Step 4.1: Upload CSV File
1. **User uploads CSV** via Streamlit interface
   - File contains reviews with columns like: `text`, `review_id`, `timestamp`
   - Optional: User provides JSON mapping for custom column names
   ```json
   {"review_text": "text", "review_id": "id", "timestamp": "date"}
   ```

2. **Backend Receives File** (`POST /process_reviews`)
   - Validates JWT token
   - Reads CSV file into pandas DataFrame
   - Auto-detects columns or uses provided mapping

#### Step 4.2: Text Preprocessing
1. **Column Detection:**
   - Text column: `text_`, `reviewText`, `review_text`, `text`, `content`, `review`
   - ID column: `review_id`, `id`, `reviewId`, `user_id`
   - Timestamp column: `date`, `timestamp`, `time`, `created_at`

2. **Text Cleaning:**
   - Convert to lowercase
   - Remove URLs and special characters
   - Normalize whitespace

#### Step 4.3: Multi-Signal Detection

**Signal 1: ML Model Prediction (Weight: 55%)**
- Cleaned text → TF-IDF vectorization
- Logistic Regression model predicts fake probability
- Output: `p_ml` (0.0 to 1.0)

**Signal 2: Generic Text Patterns (Weight: 15%)**
- Detects generic phrases: "best product", "life changing", "must buy", etc.
- Counts matches and normalizes
- Output: `h_txt` (0.0 to 1.0)

**Signal 3: Similarity Score (Weight: 15%)**
- Computes cosine similarity between reviews
- High similarity = potential duplicate/fake reviews
- Output: `h_sim` (0.0 to 1.0)

**Signal 4: Burst Detection (Weight: 15%)**
- Analyzes review timestamps
- Detects reviews posted in short time windows (10 minutes)
- High burst = potential coordinated fake reviews
- Output: `h_bst` (0.0 to 1.0)

#### Step 4.4: Fusion & Classification
1. **Weighted Fusion:**
   ```
   fake_prob = 0.55 * p_ml + 0.15 * h_txt + 0.15 * h_bst + 0.15 * h_sim
   ```

2. **Threshold Comparison:**
   - Calls `get_current_threshold(db)` function
   - Queries `system_thresholds` table, orders by `updated_at DESC`, gets most recent threshold
   - If no threshold exists, creates initial threshold (0.60) and returns it
   - If `fake_prob >= threshold` → Label: **"fake"**
   - If `fake_prob < threshold` → Label: **"genuine"**
   - Stores the threshold used in each `ProcessedReview` record for historical tracking

3. **Action Assignment:**
   - **AutoFlag**: `fake_prob >= threshold + 0.10` AND (`burst >= 0.7` OR `similarity >= 0.7`)
   - **Escalate**: `abs(fake_prob - threshold) < 0.05` (borderline cases)
   - **Downrank**: `fake_prob >= threshold` (moderate fake)
   - **Pass**: `fake_prob < threshold` (genuine)

#### Step 4.5: Database Storage
1. **Store Processed Reviews:**
   - Creates `ProcessedReview` records for each review
   - Stores: `review_id`, `text`, `fake_prob`, `label`, `action`, `signals`, `threshold`
   - Links to user via `user_id`
   - Uses batch commit with retry logic to handle database locks

2. **Return Results:**
   - Returns JSON with all reviews and their classifications
   - Streamlit displays results in a table

---

### **PHASE 5: Review Analysis & Explanation**

#### Step 5.1: View Results Table
- Streamlit displays:
  - `review_id`
  - `text` (review content)
  - `fake_prob` (probability score)
  - `label` (fake/genuine)
  - `action` (AutoFlag/Escalate/Downrank/Pass)
- Color-coded rows:
  - **Red**: Fake reviews
  - **Orange**: Borderline cases (near threshold)
  - **Green**: Genuine reviews

#### Step 5.2: Get Explanation for Review
1. **User requests explanation** (`GET /explain/{review_id}`)
   - Enters review ID or pastes review text
   - Backend finds matching `ProcessedReview`

2. **Explanation Generation:**
   - **If Gemini API available:**
     - Uses Google Gemini AI to generate natural language explanation
     - Considers ML score, signals, and context
   
   - **If Gemini unavailable (fallback):**
     - Generates explanation based on signals:
       - High similarity → "Review text is highly similar to multiple other reviews"
       - High ML score → "ML model strongly predicts manipulation patterns"
       - High burst → "Review timing indicates burst posting behavior"
   
3. **Store Explanation:**
   - Creates `Explanation` record in database
   - Caches for future requests (avoids regenerating)

4. **Display Explanation:**
   - Shows review content
   - Shows model prediction and probability
   - Shows AI-generated explanation

---

### **PHASE 6: Human Feedback & Model Improvement**

#### Step 6.1: User Provides Feedback
1. **User validates prediction:**
   - **Option 1**: "Model is Correct" → Confirms prediction
   - **Option 2**: "Submit Correction" → Provides correct label (fake/genuine)

2. **Backend processes feedback** (`POST /feedback`):
   - Creates `Feedback` record
   - Stores: `model_prediction`, `correct_label`, `fake_prob`, `threshold_before`

#### Step 6.2: Adaptive Threshold Adjustment
1. **Threshold Update Flow:**
   - User submits feedback via `POST /feedback` endpoint
   - Backend retrieves the `ProcessedReview` record from database
   - Gets current threshold using `get_current_threshold(db)` (most recent from `system_thresholds`)
   - Calculates margin: `abs(processed_review.fake_prob - current_threshold)`

2. **Threshold Update Algorithm:**
   - **If model was wrong (predicted != correct_label):**
     - **Case 1**: Predicted fake but actually genuine
       - `fake_prob >= threshold` → Increase threshold
       - Formula: `new_threshold = min(0.80, threshold + 0.02 * (0.5 + margin))`
     
     - **Case 2**: Predicted genuine but actually fake
       - `fake_prob < threshold` → Decrease threshold
       - Formula: `new_threshold = max(0.40, threshold - 0.02 * (0.5 + margin))`
   
   - **If model was correct (predicted == correct_label):**
     - Micro-calibrate towards center (0.60)
     - Formula: `new_threshold = threshold - sign(threshold - 0.60) * (0.02 * (0.5 + margin) / 2)`
     - Moves threshold slightly towards 0.60 to prevent drift

3. **Threshold Constraints:**
   - Minimum: 0.40 (prevents too many false positives)
   - Maximum: 0.80 (prevents too many false negatives)
   - Learning rate: 0.02 (controls adjustment speed)
   - Center target: 0.60 (default threshold)

4. **Database Storage:**
   - Calls `update_threshold(db, new_threshold, user.id, reason)`
   - Creates new `SystemThreshold` record (does NOT update existing)
   - Stores:
     - `threshold_value`: New threshold value
     - `updated_by_user_id`: User who triggered the update
     - `updated_at`: Timestamp (auto-generated)
     - `reason`: Description (e.g., "Feedback on review {review_id}")
   - Creates `Feedback` record linking:
     - `user_id`, `processed_review_id`, `review_id`
     - `model_prediction`, `correct_label`, `fake_prob`
     - `threshold_before`, `threshold_after` (for audit trail)

5. **Threshold Usage:**
   - Next time `get_current_threshold(db)` is called, it returns the NEW threshold
   - All future review processing uses the updated threshold
   - Each `ProcessedReview` stores the threshold that was used at processing time
   - Historical threshold values are preserved in `system_thresholds` table

---

### **PHASE 7: History & Previous Uploads**

#### Step 7.1: View Upload History
1. **Get user uploads** (`GET /user/uploads`):
   - Queries all `ProcessedReview` records for user
   - Groups reviews by upload batch (reviews within 10 minutes)
   - Returns upload metadata:
     - Upload date
     - Review count
     - Threshold used
     - Statistics (fake count, genuine count, avg fake prob, auto-flagged count)

#### Step 7.2: Load Previous Results
1. **User selects upload** from history
2. **Load detailed results** (`GET /user/uploads/{upload_id}/results`):
   - Retrieves all reviews for that upload batch
   - Returns same format as initial processing
   - Displays in results table
   - Allows downloading fake/genuine reviews as CSV

---

## 🔐 Security Features

1. **Password Hashing**: bcrypt with 72-character limit
2. **JWT Authentication**: Token-based auth with expiration
3. **OAuth 2.0**: Google OAuth integration
4. **Database Security**: SQLAlchemy ORM prevents SQL injection
5. **CORS**: Configured for cross-origin requests

---

## 🗄️ Database Schema & Table Usage

### Database Files:
- **trustguard.db**: Main SQLite database file (REQUIRED)
- **trustguard.db-shm**: Shared-memory file for WAL mode (REQUIRED)
- **trustguard.db-wal**: Write-Ahead Log file for WAL mode (REQUIRED)
- **Note**: All three files are essential. SQLite uses WAL mode for better concurrency and crash recovery.

### Tables:

#### 1. **users** - User Accounts
**Purpose**: Store user authentication and profile information
**Fields**:
- `id`: Primary key
- `email`: Unique user email (indexed)
- `password_hash`: Bcrypt hashed password (for local auth)
- `auth_provider`: "local" or "google"
- `created_at`: Account creation timestamp
- `last_login`: Last login timestamp

**Usage Flow**:
- Created during signup (`POST /auth/signup`) or Google OAuth (`GET /auth/google/callback`)
- Updated on login (`POST /auth/login`) - sets `last_login`
- Queried for authentication verification in all protected endpoints

#### 2. **processed_reviews** - Review Analysis Results
**Purpose**: Store all processed reviews with their predictions and metadata
**Fields**:
- `id`: Primary key
- `user_id`: Foreign key to `users.id` (indexed)
- `review_id`: Original review identifier (indexed)
- `text`: Full review text content
- `fake_prob`: Calculated fake probability (0.0-1.0)
- `label`: Classification result ("fake" or "genuine")
- `action`: Recommended action ("AutoFlag", "Escalate", "Downrank", "Pass")
- `signals`: JSON object with signal scores `{"ml": float, "text": float, "burst": float, "sim": float}`
- `threshold`: Threshold value used at processing time (for historical tracking)
- `created_at`: Processing timestamp (indexed)

**Usage Flow**:
- Created in batch during CSV processing (`POST /process_reviews`)
- Each review is stored with all analysis results
- Queried for:
  - Explanation generation (`GET /explain/{review_id}`)
  - Feedback submission (`POST /feedback`)
  - Upload history (`GET /user/uploads`)
  - Results retrieval (`GET /user/uploads/{upload_id}/results`)
- Grouped by `created_at` timestamp (10-minute windows) for upload batching

#### 3. **explanations** - AI-Generated Explanations
**Purpose**: Cache AI-generated explanations to avoid regeneration
**Fields**:
- `id`: Primary key
- `processed_review_id`: Foreign key to `processed_reviews.id` (indexed)
- `review_id`: Review identifier for quick lookup (indexed)
- `explanation_text`: Generated explanation text
- `created_at`: Generation timestamp

**Usage Flow**:
- Created when user requests explanation (`GET /explain/{review_id}`)
- First checks if explanation exists in database
- If exists: Returns cached explanation
- If not: Generates new explanation (Gemini AI or fallback), stores it, then returns
- Prevents redundant API calls and improves response time

#### 4. **feedbacks** - User Feedback & Threshold Updates
**Purpose**: Track user corrections and threshold adjustment history
**Fields**:
- `id`: Primary key
- `user_id`: Foreign key to `users.id` (indexed)
- `processed_review_id`: Foreign key to `processed_reviews.id` (indexed)
- `review_id`: Review identifier (indexed)
- `model_prediction`: What the model predicted ("fake" or "genuine")
- `correct_label`: What user says is correct ("fake" or "genuine")
- `fake_prob`: Fake probability from original prediction
- `threshold_before`: Threshold value before adjustment
- `threshold_after`: Threshold value after adjustment
- `created_at`: Feedback timestamp (indexed)

**Usage Flow**:
- Created when user submits feedback (`POST /feedback`)
- Stores complete audit trail of:
  - What model predicted vs. what user corrected
  - Threshold values before and after adjustment
  - Links to user and processed review
- Used for:
  - Model improvement analysis
  - Threshold adjustment history
  - Quality assurance tracking

#### 5. **system_thresholds** - Threshold History
**Purpose**: Maintain complete history of threshold changes with audit trail
**Fields**:
- `id`: Primary key
- `threshold_value`: Threshold value (Float)
- `updated_by_user_id`: Foreign key to `users.id` (who triggered the change)
- `updated_at`: Timestamp of change (default: current time)
- `reason`: Text description of why threshold was changed

**Usage Flow**:
- **Initialization**: Created automatically if no threshold exists (value: 0.60, reason: "Initial threshold")
- **Retrieval**: `get_current_threshold(db)` queries table, orders by `updated_at DESC`, returns most recent
- **Update**: `update_threshold(db, new_value, user_id, reason)` creates NEW record (does NOT update existing)
- **Why append-only**: Preserves complete history of all threshold changes
- **Current threshold**: Always the most recent record (by `updated_at`)
- **Used in**:
  - Review processing (`POST /process_reviews`) - gets current threshold
  - Free text explanation (`POST /explain_free_text`) - gets current threshold
  - Feedback submission (`POST /feedback`) - gets current, creates new

### Relationships:
- **User → ProcessedReview** (one-to-many): Each user can have many processed reviews
- **User → Feedback** (one-to-many): Each user can provide multiple feedbacks
- **User → SystemThreshold** (one-to-many): Each user can trigger threshold updates
- **ProcessedReview → Explanation** (one-to-many): Each review can have multiple explanations (cached)
- **ProcessedReview → Feedback** (one-to-many): Each review can receive multiple feedbacks
- **ProcessedReview → User** (many-to-one): Each review belongs to one user

---

## 📊 API Endpoints Summary

### Authentication:
- `POST /auth/signup` - Create account
- `POST /auth/login` - Login with email/password
- `GET /auth/google/login` - Initiate Google OAuth
- `GET /auth/google/callback` - OAuth callback
- `GET /auth/me` - Get current user info
- `POST /auth/logout` - Logout
- `GET /auth/verify` - Verify token

### Review Processing:
- `POST /process_reviews` - Upload and process CSV
- `GET /explain/{review_id}` - Get explanation for review

### History & Feedback:
- `GET /user/uploads` - Get upload history
- `GET /user/uploads/{upload_id}/results` - Get upload results
- `POST /feedback` - Submit feedback

### Health:
- `GET /health` - Health check

---

## 🚀 Quick Start Commands

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train model (first time only)
python scripts/train.py

# 3. Start backend (Terminal 1)
cd backend
uvicorn main:app --reload --host 127.0.0.1 --port 8000

# 4. Start frontend (Terminal 2)
cd streamlit_app
streamlit run app.py

# 5. Open browser
# http://localhost:8501
```

---

## 🔧 Configuration

### Key Settings (in `.env`):
- `THRESHOLD_INIT`: Initial fake detection threshold (default: 0.60)
- `WEIGHTS`: Signal fusion weights (ml: 0.55, text: 0.15, burst: 0.15, sim: 0.15)
- `ACCESS_TOKEN_EXPIRE_MINUTES`: JWT token expiration (default: 120)

### ML Model Settings:
- Algorithm: Logistic Regression
- Vectorizer: TF-IDF (1-2 grams, min_df=3, max_features=100,000)
- Class weights: Balanced

---

## 📝 Notes

### Database:
- **SQLite with WAL mode**: Enables concurrent read/write access
- **Required files**: `trustguard.db`, `trustguard.db-shm`, `trustguard.db-wal` (all required)
- **Retry logic**: Handles database locks with exponential backoff
- **Batch commits**: Reviews are stored in batches with retry mechanism

### Authentication:
- **JWT tokens**: Stateless authentication (no session storage needed)
- **OAuth states**: Stored in-memory dictionary (not in database) for CSRF protection
- **Password hashing**: bcrypt with 72-character limit protection

### Performance:
- **Explanation caching**: Explanations stored in database to avoid regenerating
- **Batch processing**: CSV reviews processed and stored in batches
- **Indexed fields**: User IDs, review IDs, timestamps are indexed for fast queries

### Threshold Management:
- **Adaptive learning**: Threshold adjusts based on user feedback
- **History preservation**: All threshold changes are stored (append-only)
- **Current threshold**: Always the most recent record in `system_thresholds`
- **Per-review tracking**: Each `ProcessedReview` stores the threshold used at processing time

### Data Flow:
1. **Processing**: CSV → ML analysis → Store in `processed_reviews` with current threshold
2. **Explanation**: User request → Check cache in `explanations` → Generate if needed → Store & return
3. **Feedback**: User correction → Calculate new threshold → Store in `system_thresholds` → Store in `feedbacks`
4. **History**: Group `processed_reviews` by timestamp → Display upload batches with statistics

