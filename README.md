# CyberGuard AI

**Real-time communication. Intelligent protection.**

CyberGuard AI is an industry-grade real-time private messaging platform with an integrated Machine Learning-based cyber aggression detection system. It combines the UX patterns of modern messaging apps (WhatsApp, Telegram, Discord) with AI-powered content safety — all built on Flask, Socket.IO, MySQL, and scikit-learn.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Features](#features)
3. [Architecture](#architecture)
4. [Technology Stack](#technology-stack)
5. [Project Structure](#project-structure)
6. [Prerequisites](#prerequisites)
7. [Installation](#installation)
8. [Database Setup (XAMPP + phpMyAdmin)](#database-setup-xampp--phpmyadmin)
9. [ML Model Training & Real-Time Pipeline](#ml-model-training--real-time-pipeline)
10. [Running the Application](#running-the-application)
11. [Configuration](#configuration)
12. [API Reference](#api-reference)
13. [Socket.IO Events](#socketio-events)
14. [Security Notes](#security-notes)
15. [Troubleshooting](#troubleshooting)
16. [Testing Checklist](#testing-checklist)

---

## Project Overview

CyberGuard AI detects and blocks aggressive or harmful messages in real time using a **hybrid multi-stage detection pipeline** (`detection_engine.py`) backed by a calibrated scikit-learn classifier (`SGDLogLoss(a=1e-05)`) and a secondary 11-class subtype classifier. When a message is flagged as aggressive, it is **not delivered** to the recipient — the sender receives an AI Safety Alert with `category`, `severity`, `violations`, and a human-readable `explanation`, a violation is recorded, and the event is logged for safety auditing.

The pipeline balances strict safety on unambiguous threats with **contextual classification** on ambiguous wording. For example:

- `"That concert was fucking incredible"` → **ALLOW** (profanity in positive context)
- `"Dont kill yourself working late tonight"` → **ALLOW** (safe idiom)
- `"he told me fuck you"` → **WARN** (framed reported speech — not hard-blocked)
- `"You are a fucking waste of oxygen"` / `"unalive yourself"` → **BLOCK** (`CRITICAL` / `SEVERE_THREAT`)
- `"kill"` followed by `"yourself"` → **BLOCK** (`context` / split-message evasion)

---

## Features

### Messaging
- Real-time 1-to-1 messaging via Flask-SocketIO
- Persistent chat history (MySQL)
- Offline message delivery with unread counts and persistent message notifications
- "New Messages" divider for unread messages
- Typing indicators
- Message delivery & read receipts (single/double check marks via `message_delivered` and `message_read`)
- Date separators
- Message deletion (for me / for everyone)
- Conversation clearing
- Infinite scroll pagination

### Social
- User registration with strong password validation
- Secure login/logout with hashed passwords (Werkzeug)
- User profiles (display name, avatar initials)
- Friend request system (send, accept, reject, remove with history & audit cleanup)
- User search by username
- Friend-scoped online/offline presence respecting user `onlineStatus` preferences

### AI Safety
- Real-time **multi-stage aggression detection** (`1.34 ms/msg` holdout, `2.90 ms/msg` end-to-end on CPU) on every outgoing message
- Shared normalization (`text_preprocessing.py`) handling HTML entities, zero-width chars, combining diacritics, Cyrillic/Greek homoglyphs, asterisk-censored words (`f**k`, `k*ll`), stretched unnatural doubles (`stuuuupid` → `stupid` while keeping valid doubles like `fool`/`good`/`boss`), joined threats (`killyourself`, `godie`), abbreviations (`stfu`, `gtfo`), leetspeak (`s t 0 p 1 d`, `@$$hole`), and high-signal emojis
- Runtime hardening for coded/algospeak self-harm (`unalive yourself`, `infinite nap`, `uninstall life`), partial-space splitting (`s t up i d`), standalone slurs (`stupid`, `fool`, etc.), indirect competence/dismissal abuse, hostile emoji combos, British & colloquial directed insults (`dumbass`, `waste fellow`, `prat`, etc.), and Hinglish/Tenglish slurs (`vedhava`, `gadha`, `moosuko`, `chup reh`, `chutiya`, `erripuka`, etc.)
- **Multi-turn conversation context** (thread-safe in-memory ring buffer in `app.py`) catching 2–4 message split-smuggling (`"kill"` → `"yourself"`, `"kill"` → `"your"` → `"self"`) and post-block escalation (`"do it"`, `"cry about it"`)
- Calibrated `SGDLogLoss(a=1e-05)` model on compact `float32` `word (1–3)` + `char_wb (3–5)` TF-IDF features (`160,883` features, `block_threshold=0.860`, `warn_threshold=0.705`, `ECE=0.0234`, `Safe FPR=0.0415`)
- **3-tier moderation output (`ALLOW / WARN / BLOCK`)**, severity levels (`NONE / LOW / MEDIUM / HIGH / CRITICAL`), soft-warning toast (`message_warning`), human-readable `explanation`, and an 11-class subtype classifier (`model/category_model.pkl`) run only on warned/blocked messages
- AI Safety Alert modal displaying `category`, `severity`, `violations`, and `reason`
- Atomic violation tracking (`persist_blocked_message` with `FOR UPDATE` locking) and risk levels (`LOW → MEDIUM → HIGH → CRITICAL`)
- Blocked message storage in MySQL for safety auditing (without plaintext message logging)

### UI/UX
- Dark cybersecurity theme with electric blue accents
- Glassmorphism, subtle gradients, glow effects
- Skeleton loaders, toast notifications, modals
- Responsive: mobile (320px), tablet (768px), desktop (1280px+)
- Accessible: semantic HTML, ARIA labels, keyboard navigation, focus states
- Connection status indicator
- Empty states for all views

---

## Architecture

```
Browser
  │  HTTP / REST + WebSocket / Socket.IO
  ▼
Flask Application
  ├── Flask Routes (REST API + page rendering)
  ├── Flask-SocketIO (real-time events)
  ├── Authentication / Sessions
  ├── Chat Logic + In-Memory Context Buffer (last 4 turns/pair)
  ├── Detection Engine (detection_engine.py + text_preprocessing.py)
  └── MySQL Database (via XAMPP)
```

**Real-Time Detection Pipeline:**

```
Message + Recent Sender Context
  │
  ▼
Stage 1: Severe Threats, Coded Self-Harm & Stalking  ──► BLOCK (CRITICAL / SEVERE_THREAT)
  │ (safe-idiom guard for "don't kill yourself working/studying")
  ▼
Stage 1.5: Direct Abuse, Hostile Emojis & Multilingual ──► BLOCK (HIGH / DIRECT_ABUSE)
  │ (reported-speech guard & single-word "the word" exemption)
  ▼
Stage 1.75: Multi-Turn Context & Escalation          ──► BLOCK (HIGH/CRITICAL / ESCALATION)
  │ (split-message smuggling & post-block hostile follow-ups)
  ▼
Stage 2: Shared preprocess_for_ml → Compact TF-IDF → SoftVote(LRu+CalLR+SVC)
  │
  ├── p < 0.705  ──────────────────────────────► ALLOW (Deliver)
  ├── 0.705 ≤ p < 0.860  ──────────────────────► WARN  (Allow + Low Severity + Subtype)
  └── p ≥ 0.860  ──────────────────────────────► BLOCK (Subtype + Severity + Explanation
                                                        + Violation + Store)
```

---

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Backend | Python 3.11+, Flask 3.0 |
| Real-time | Flask-SocketIO 5.3, Eventlet, Socket.IO 4.8.3 |
| Database | MySQL (XAMPP), phpMyAdmin |
| DB Driver | mysql-connector-python, Flask-MySQLdb |
| ML | scikit-learn (1.5.1), pandas, NumPy, joblib, TF-IDF, matplotlib |
| Config | python-dotenv |

---

## Project Structure

```
cyberguard-ai/
├── app.py                    # Flask application (routes, API, Socket.IO, context buffer)
├── config.py                 # Configuration from environment variables
├── detection_engine.py       # 3-stage + multi-turn detection engine (predict_aggression)
├── text_preprocessing.py     # Shared text normalization (train/eval/serve)
├── prepare_dataset.py        # Reproducible clean dataset builder from raw sources
├── train_model.py            # Training, calibration, CV, benchmarking & subtype head
├── evaluate_model.py         # Holdout reproducibility, plots & 49-case regression suite
├── demo_review.py            # Review demo (frozen model SHA-256 + red-team + multi-turn)
├── requirements.txt          # Python dependencies
├── .env.example              # Environment configuration template
├── README.md
│
├── model/
│   ├── model.pkl             # Trained SGDLogLoss(a=1e-05) classifier (sklearn 1.10.0)
│   ├── vectorizer.pkl        # Compact float32 TF-IDF FeatureUnion (word 1-3 + char 3-5, 160,883 features)
│   ├── category_model.pkl    # Secondary 11-class abuse subtype classifier
│   ├── model_metadata.json   # Split sizes, thresholds, metrics & CV metadata
│   ├── benchmark_results.json# Multi-model held-out comparison table
│   ├── benchmark_curves.npz  # Saved ROC/PR test probability curves
│   ├── plots/                # Generated evaluation PNG charts
│   └── backups/              # Timestamped backups of previous live models
│
├── datasets/
│   ├── cleaned_dataset.csv   # Rebuilt clean dataset (68,532 unique rows + source/subtype)
│   └── dataset_report.json   # Dataset build statistics and class balance report
│
├── logs/
│   ├── user_activity.log
│   └── error.log
│
├── templates/
│   ├── base.html             # Base template
│   ├── index.html            # Landing page
│   ├── login.html            # User login
│   ├── register.html         # User registration
│   ├── dashboard.html        # Main chat interface
│   ├── profile.html          # User profile
│   ├── settings.html         # User settings
│
├── static/
│   ├── css/
│   │   ├── main.css          # Design system, components
│   │   ├── auth.css          # Landing & auth pages
│   │   ├── dashboard.css     # Sidebar, layout, profile, settings
│   │   ├── chat.css          # Chat area, messages, composer
│   │   └── responsive.css    # Responsive breakpoints
│   ├── js/
│   │   ├── app.js            # Core utilities (API, toast, modal)
│   │   ├── auth.js           # Login and registration
│   │   ├── socket.js         # Socket.IO connection manager
│   │   ├── dashboard.js      # Sidebar, chat list, friend requests
│   │   ├── chat.js           # Message display, sending, typing
│   │   ├── notifications.js  # Notification panel & badges
│   └── images/
│
└── database/
    └── schema.sql            # MySQL schema (import to phpMyAdmin)
```

---

## Prerequisites

- **Windows 10/11** (or macOS/Linux)
- **XAMPP** with Apache and MySQL
- **Python 3.11+**
- **VS Code** (recommended) or any code editor

---

## Installation

### 1. Download / Clone the Project

Place the project folder in your desired location, e.g. `C:\cyberguard-ai`

### 2. Create a Python Virtual Environment

Open a terminal in the project folder:

```bash
python -m venv venv
```

**Activate:**

- **Windows:** `venv\Scripts\activate`
- **macOS/Linux:** `source venv/bin/activate`

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

Copy the example config and edit:

```bash
copy .env.example .env      # Windows
cp .env.example .env        # macOS/Linux
```

Edit `.env` with your settings (MySQL password, secret key, threshold).

---

## Database Setup (XAMPP + phpMyAdmin)

### 1. Start XAMPP

Open **XAMPP Control Panel** and start:
- **Apache**
- **MySQL**

### 2. Import the Schema

1. Open **phpMyAdmin** in your browser: `http://localhost/phpmyadmin`
2. Click **Import** in the top menu
3. Choose file: `database/schema.sql` from the project folder
4. Click **Go** to execute

This creates the `cyber_aggression_copy` database with all tables, indexes, and constraints.

### 3. Verify

In phpMyAdmin, confirm the `cyber_aggression_copy` database exists with these tables:
- `users`, `friend_requests`, `friendships`, `chat_messages`
- `abusers`, `blocked_messages`, `chat_read_status`, `notifications`, `user_activity`

---

## ML Model Training & Real-Time Pipeline

The project ships with pre-trained, CPU-efficient scikit-learn 1.10.0 artifacts in `model/` (`1.34 ms/msg` holdout, `2.90 ms/msg` end-to-end latency on CPU):

- **Shared preprocessing (`text_preprocessing.py`):** Used identically across dataset prep, training, evaluation, and inference — preserving stopwords, negations, and valid double letters (`fool`, `good`, `well`, `boss`, `class`) while collapsing stretched unnatural doubles (`stuuuupid` → `stupid`) and handling HTML entities, zero-width characters, combining diacritics (`fück`, `k̇i̇l̇l`), Cyrillic/Greek homoglyphs, asterisk-censored words (`f**k`, `k*ll`), joined threats (`killyourself`, `godie`), abbreviations (`stfu`, `gtfo`, `urself`), spaced/dotted leetspeak (`s t 0 p 1 d`, `s.t.0.p.1.d`, `@$$hole`), and high-signal emojis (`🖕`, `🔪`, `🤡`, `❤️`, `😊`).
- **Multi-stage real-time detection (`detection_engine.py`):**
  1. **Stage 1 (`SEVERE_THREAT`, `CRITICAL`):** Unconditional hard-block for direct, indirect, coded/algospeak (`unalive yourself`, `infinite nap`, `uninstall life`, `toaster bath`), partial-space (`k i ll yourself`), and stalking/doxxing threats (with a narrow safe-idiom guard for `"don't kill yourself working/studying/trying"`).
  2. **Stage 1.5 (`DIRECT_ABUSE`, `HIGH`):** Targeted directed-insult rules, partial-space split-word reconstruction (`s t up i d` → `stupid`), standalone slurs (`stupid`, `fool`, etc.), compact evasion (`fu ck yo u`, `f@ck you`, `a55hole`), text-speak (`u r a l0s3r`), hostile emojis (`🖕`, `🔪🩸`, `you are a 🤡`), and Hinglish/Tenglish slurs/insults — with a tight reported-speech guard (`"he told me"`, `"the word"` single-word meta-reference) that never exempts full second-person attacks.
  3. **Stage 1.75 (`context`, `HIGH`/`CRITICAL`):** Thread-safe per-conversation context check (last 4 turns in `app.py`) catching 2–4 message split-smuggling (`"kill"` → `"yourself"`, `"kill"` → `"your"` → `"self"`) and post-block hostile follow-ups (`"do it"`, `"cry about it"`).
  4. **Stage 2 (Calibrated ML):** Compact `float32` TF-IDF (`word 1–3` + `char_wb 3–5`, `min_df=3`, `160,883` features) + `SGDLogLoss(a=1e-05)` returning **3-tier `ALLOW / WARN / BLOCK`** decisions (`warn_threshold=0.705`, `block_threshold=0.860`), severity, human-readable `explanation`, and a secondary 11-class subtype classifier (`model/category_model.pkl`, shared vectorizer, run only on warned/blocked messages).

### Rebuild Dataset

```bash
python prepare_dataset.py
```

Builds `datasets/cleaned_dataset.csv` (`68,522` deduplicated rows after preprocessing with `source` and `subtype` columns) and `datasets/dataset_report.json` from the raw sources (fixing misspelled `Not-Bullying` labels in `dataset1`, dropping noisy `other_cyberbullying` and `#mkr` artifacts in `dataset2`, and filtering `dataset4` by `>= 0.66` annotator agreement).

### Train & Benchmark

```bash
python train_model.py --dataset1-weight 2.0 --short-msg-weight 1.5
```

Benchmarks TF-IDF n-gram/df/weight configs, sweeps regularization `C` over `[0.5, 1.0, 2.0, 4.0]`, compares 7 classifiers (`ComplementNB`, unbalanced/balanced `LogisticRegression`, `CalibratedLR`, `CalibratedLinearSVC`, `SGDLogLoss`, `SoftVote`), augments the training split with `57` hard-negative safe and `34` paraphrased hard-positive examples, runs Platt calibration (`ECE=0.0234`) + threshold sweep (`0.50`–`0.90`) + 5-fold Stratified CV, and trains `model/category_model.pkl` natively under `scikit-learn 1.10.0`. Previous live artifacts are automatically backed up to a timestamped `model/backups/` folder. Pass `--no-export` to benchmark without overwriting `model/`.

### Evaluate & Review Demo

```bash
python evaluate_model.py   # Holdout reproducibility + plots + 49-case regression suite
python demo_review.py      # Review demo: frozen model SHA-256 + red-team + multi-turn (47/47)
```

Verifies exact holdout reproducibility (`Recorded training report matches: True`), prints per-source, length-slice, and multi-model benchmark tables, regenerates charts in `model/plots/`, and runs the 49-case 3-stage + red-team regression suite.

Current held-out performance (`13,705` messages): **Accuracy `0.8929` | Precision `0.9877` | Recall `0.8757` | F1 `0.9283` | ROC-AUC `0.9723` | PR-AUC `0.9921` | Brier `0.0518` | ECE `0.0234` | Safe FPR `0.0415`** (combined `WARN+BLOCK` Recall **`0.9339`**; 5-fold CV AUC **`0.9691±0.0017`**; 11-class subtype head **`92.55%` accuracy / `0.9291` weighted F1**).

---

## Running the Application

### 1. Ensure XAMPP MySQL is Running

Verify MySQL is started in XAMPP Control Panel (green indicator).

### 2. Start the Flask Server

```bash
python app.py
```

### 3. Open the Application

Navigate to: **http://localhost:5000**

---

## Configuration

All settings are in `.env` (copy from `.env.example`):

| Setting | Default | Description |
|---------|---------|-------------|
| `SECRET_KEY` | change-this | Flask session secret key |
| `MYSQL_HOST` | 127.0.0.1 | MySQL host |
| `MYSQL_USER` | root | MySQL username |
| `MYSQL_PASSWORD` | (empty) | MySQL password |
| `MYSQL_DB` | cyber_aggression_copy | Database name (must match `database/schema.sql`) |
| `MYSQL_PORT` | 3306 | MySQL port |
| `AGGRESSION_THRESHOLD` | `0.860` (from metadata) | Optional ML hard-block threshold override (0–1) |
| `WARN_THRESHOLD` | `0.705` (from metadata) | Optional ML soft-warning threshold override (0–1) |
| `HOST` | `0.0.0.0` | Server bind host (`127.0.0.1` for local-only) |
| `DEBUG` | `false` | Flask/Socket.IO debug mode (`true`/`false`) |
| `CORS_ALLOWED_ORIGINS` | (empty / same-origin) | Comma-separated allowed Socket.IO origins |
| `SESSION_COOKIE_SECURE` | `false` | Set `true` when serving over HTTPS |
| `SESSION_EXPIRY_HOURS` | 24 | Session lifetime |

---

## API Reference

### Authentication
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/auth/register` | Create account |
| POST | `/api/auth/login` | User login |
| POST | `/api/auth/logout` | User logout |
| GET | `/api/auth/me` | Current user info |

### Users
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/users` | List friends |
| GET | `/api/users/search?q=` | Search users |
| GET | `/api/users/<username>` | Get user profile |

### Friends
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/friends/request` | Send friend request |
| GET | `/api/friends/requests` | List pending requests |
| POST | `/api/friends/request/<id>/accept` | Accept request |
| POST | `/api/friends/request/<id>/reject` | Reject request |
| DELETE | `/api/friends/<username>` | Remove friend |

### Messages
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/messages/<username>` | Get chat history |
| GET | `/api/messages/<username>/unread-count` | Unread count |
| DELETE | `/api/messages/<id>` | Delete message |
| DELETE | `/api/messages/<username>/clear` | Clear conversation |

### Profile
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/profile` | Get profile |
| PUT | `/api/profile` | Update profile |

### Notifications
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/notifications` | List notifications |
| POST | `/api/notifications/<id>/read` | Mark as read |
| POST | `/api/notifications/read-all` | Mark all read |

---

## Socket.IO Events

### Client → Server
| Event | Data | Description |
|-------|------|-------------|
| `join_chat` | `{username}` | Join conversation room |
| `leave_chat` | `{username}` | Leave conversation room |
| `send_message` | `{receiver, message}` | Send a message (multi-stage ML-checked) |
| `message_delivered` | `{message_id}` | Acknowledge message delivery from recipient |
| `typing_start` | `{receiver}` | Typing indicator start |
| `typing_stop` | `{receiver}` | Typing indicator stop |
| `message_read` | `{username}` | Mark messages as read |

### Server → Client
| Event | Data | Description |
|-------|------|-------------|
| `receive_message` | Message object | Incoming message |
| `message_sent` | Message object | Send confirmation |
| `message_delivered` | `{message_id}` | Delivery confirmation to sender |
| `message_warning` | Alert data | Soft 3-tier `WARN` notification for borderline messages |
| `message_blocked` | Alert data | AI blocked the message (`category`, `severity`, `action`, `violations`, `reason`) |
| `user_online` | `{username}` | User came online |
| `user_offline` | `{username}` | User went offline |
| `typing_start` | `{sender}` | Contact is typing |
| `typing_stop` | `{sender}` | Contact stopped typing |
| `message_read_receipt` | `{reader}` | Messages were read |
| `new_friend_request` | Request data | Incoming friend request |
| `friend_request_accepted` | `{from}` | Request accepted |
| `friend_request_rejected` | `{from}` | Request rejected |
| `error` | `{message}` | Error occurred |

---

## Security Notes

- **Passwords** are hashed using Werkzeug's `generate_password_hash` (PBKDF2-SHA256). Plaintext passwords are never stored or returned in API responses.
- **SQL Injection** prevention: all database queries use parameterized queries via `mysql.connector`. No string concatenation in SQL.
- **XSS** prevention: all user-generated content is HTML-escaped in the frontend via `escapeHtml()`.
- **Session & CSRF security**: `SECRET_KEY` required via `.env`, `HttpOnly` / `SameSite=Lax` / configurable `Secure` session cookies, and CSRF token verification (`X-CSRF-Token` / `csrf_token`) on all state-changing HTTP routes.
- **Socket.IO origin & privacy**: Configurable `CORS_ALLOWED_ORIGINS` (defaults to same-origin), session guards and friend-verification on chat/typing/read Socket.IO rooms, and friend-scoped online/offline presence respecting `onlineStatus`.
- **Rate limiting & abuse throttling**: Sliding-window rate limits on `/api/auth/login`, `/api/auth/register`, `/api/friends/request`, and Socket.IO `send_message`, plus a temporary cooldown after repeated blocked messages (`>= 5` in 60s).
- **Authentication decorators**: `@login_required` protect all endpoints.
- **Authorization checks**: users can only access their own data; message deletion verifies ownership.
- **ML is authoritative**: the backend always runs aggression detection and persists blocked attempts atomically via `persist_blocked_message()`. Client-side results are never trusted.
- **Input validation**: username format, email format, password strength, message length limits.
- **Error handling**: Python stack traces and raw message text are never exposed to users or written to `error.log`.

---

## Troubleshooting

### MySQL Connection Failed
- Ensure XAMPP MySQL is running (green in Control Panel)
- Check `.env` MySQL credentials match your XAMPP setup
- Default XAMPP MySQL has no password (empty `MYSQL_PASSWORD`)
- Verify the `cyber_aggression_copy` database was imported

### Socket.IO Not Connecting
- Ensure you're accessing via `http://localhost:5000` (not the file directly)
- Check browser console for connection errors
- The Flask server must be running with `python app.py`

### Model Not Loading
- Ensure `model/model.pkl` and `model/vectorizer.pkl` exist (and optional `model/category_model.pkl` for subtype tagging)
- If missing, run `python train_model.py --dataset1-weight 2.0 --short-msg-weight 1.5` (automatically backs up any existing artifacts to `model/backups/`)
- The app reads the validated thresholds from `model/model_metadata.json` unless `AGGRESSION_THRESHOLD` / `WARN_THRESHOLD` are explicitly set in `.env`

### Eventlet Installation Issues (Windows)
```bash
pip install eventlet==0.36.1
```
If eventlet fails, you can temporarily change `async_mode` in `app.py` to `threading`:
```python
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")
```

### NLTK Data Download Issues
NLTK data is downloaded automatically on first run. If it fails:
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
```

### Port 5000 Already in Use
Change the port in `app.py`:
```python
socketio.run(app, host="0.0.0.0", port=5001, debug=True)
```

---

## Testing Checklist

- [ ] Registration works (validates username, email, strong password)
- [ ] Login works
- [ ] Logout works
- [ ] Session protection works (redirects to login when not authenticated)
- [ ] MySQL connection works
- [ ] Friend request sent successfully
- [ ] Friend request accepted successfully
- [ ] Friend request rejected successfully
- [ ] Remove friend works
- [ ] Real-time messaging works (messages appear instantly)
- [ ] Offline delivery works (messages received on next login)
- [ ] Unread counts display correctly
- [ ] "New Messages" divider appears for unread messages
- [ ] Typing indicator works
- [ ] Online/offline status updates in real time
- [ ] Read receipts work (double check marks)
- [ ] Message deletion works (for me and for everyone)
- [ ] AI detection blocks aggressive messages
- [ ] Blocked messages are stored in database
- [ ] Violations increment per blocked message
- [ ] AI Safety Alert modal appears for blocked messages
- [ ] Responsive UI works on mobile/tablet/desktop
- [ ] Database schema imports into phpMyAdmin
- [ ] No plaintext passwords stored
- [ ] No SQL injection vulnerabilities
- [ ] No mock data or fake functionality
- [ ] No console-breaking JavaScript errors

---

## License

This project is built for educational and research purposes.

© 2025 CyberGuard AI. Built for safer digital communication.
