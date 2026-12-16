# Poker Hole-Card Detection System — Version 0 (TypeScript + Express)

Version 0 is a **single-camera card detection & recognition prototype** written cleanly in **TypeScript + Express**:

> Place two cards in front of one webcam → capture frames in the browser (or upload an image) → detect both card corners → recognize rank & suit → stabilize across multiple frames.

The CV pipeline runs **100% in pure TypeScript** (zero native C++ OpenCV addon or WASM memory-leak headaches), so the exact same code runs in **Node/Express** and the **Browser**.

---

## Project Layout

```text
poker-stream/
├── src/
│   ├── cv/                 # Universal pure-TypeScript CV engine (Node + Browser)
│   │   ├── types.ts        # Shared frame, mask, candidate, prediction types
│   │   ├── config.ts       # All tunable thresholds (documented)
│   │   ├── preprocess.ts   # Stage 1: Integral/box adaptive strokes + dark_ratio
│   │   ├── detector.ts     # Stage 2: (Rank, Suit) corner detection + '10' merge + deskew
│   │   ├── templates.ts    # Glyph normalization + two-tier template library
│   │   ├── recognizer.ts   # Stage 3: NCC matching + Red/Black gating + confidence gate
│   │   ├── tracker.ts      # Stage 4: Multi-frame consensus buffer
│   │   └── pipeline.ts     # High-level analyzeFrame() entrypoint
│   ├── server/             # Express backend + PNG template persistence
│   │   ├── imageIo.ts      # PNG & JPEG encode/decode
│   │   ├── templateStore.ts# Reads/writes templates/default & templates/deck PNGs
│   │   ├── app.ts          # Express routes (/api/health, /api/templates, /api/detect-frame)
│   │   └── index.ts        # HTTP entrypoint (port 3000)
│   ├── client/             # Browser live webcam + debug + deck calibration UI
│   │   ├── index.html
│   │   ├── styles.css
│   │   └── main.ts
│   └── cli/
│       └── testImage.ts    # CLI image runner (`npm run test:image -- photo.jpg`)
├── templates/
│   ├── default/            # Baseline rank & suit PNG templates
│   └── deck/               # Your deck-calibrated PNGs (created via UI or API)
└── tests/
    ├── pipeline.test.ts    # Pure TS CV pipeline tests
    └── server.test.ts      # Express API tests
```

---

## How the CV Pipeline Works

### Why Corner-Index Detection Instead of 4-Corner Card Rectangles?
During a real poker peel:
- Card 2 overlaps Card 1, hiding most of Card 1.
- Fingers cover the top-right and edges of Card 2.
- The card bends downward into shadow, creating a steep brightness gradient.

So Version 0 detects **card corner indices** directly — a **Rank** symbol stacked directly above a **Suit** pip of matching ink color on light, low-saturation cardstock:

1. **Stage 1 (`src/cv/preprocess.ts`)**:
   - `strokeMask`: fast separable O(W·H) adaptive threshold isolates crisp Rank strokes without merging into dark fingers above the card.
   - `darkRatio`: `1 - gray / paperBg` against a monotonic-deque dilated local paper envelope keeps solid Suit pips (`♥`, `♠`, `♦`, `♣`) filled even when the bottom of a curved card falls into shadow.
2. **Stage 2 (`src/cv/detector.ts`)**:
   - Connected-component BFS (`Int32Array` queue), local paper validation (`p85`, saturation, ink contrast), vertical waist split if Rank touches Suit, `'1' + '0' → '10'` merge, below-Rank Suit search, Red/Black `R - G` discrimination, and tilt deskewing.
3. **Stage 3 (`src/cv/recognizer.ts`)**:
   - Soft-blurred normalized cross-correlation (`ncc`) + aspect-ratio compatibility across **13 ranks + 4 suits**, gated by Red/Black ink color and confidence thresholds.
4. **Stage 4 (`src/cv/tracker.ts`)**:
   - Sliding-window multi-frame consensus (`3+` hits out of `5` frames) eliminates single-frame flicker.

---

## Commands

```bash
# Install dependencies
npm install

# Run development server (Express API on :3000 + Vite live UI on :5173)
npm run dev

# Or build & serve everything from Express alone on http://localhost:3000
npm run build
npm start

# Test offline on any JPEG/PNG photo from CLI
npm run test:image -- path/to/frame.jpg --debug

# Typecheck & run Vitest suite
npm run typecheck
npm test
```

---

## Quick Usage Walkthrough

1. Start the app with `npm run dev` and open `http://localhost:5173` (or `npm run build && npm start` → `http://localhost:3000`).
2. Select your USB webcam (e.g. **Lenovo FHD Webcam** or **Ausha Webcam**) and click **Start Camera** — or click **Test Image** to load a saved photo.
3. Switch **View** between **Live Overlay**, **Stage 1a: Adaptive Strokes**, and **Stage 1b: Dark Ratio (Suit)** to inspect how every pixel is processed.
4. **Calibrate to your deck (1 minute)**: hold a card in front of the camera, click **Freeze Frame**, click the candidate box (or select `#0`), pick its true Rank & Suit, and click **Save to Deck Templates**. Express writes crisp PNGs into `templates/deck/` and updates recognition immediately.

---

## Roadmap: V0 → V1 → V2

- **Version 1 (Dual Camera + Peel Trigger + Seats)**:
  - Open two USB webcams simultaneously in the browser capture view (or worker nodes).
  - Add seat/player ROI regions per camera + peel-motion burst selector.
- **Version 2 (Broadcast Backend + OBS Overlay)**:
  - Attach `ws` WebSockets directly to the existing Express HTTP server (`hole_cards_detected`, `hand_reset`).
  - Add configurable stream-delay queue + `/overlay` OBS Browser Source route.

---

## OAuth 2.0 Authentication & Private OBS Overlays

Set either or both OAuth providers (`SESSION_SECRET` + Google and/or GitHub credentials) in your environment (or Render Dashboard → **Environment**):

- `SESSION_SECRET`: Random 32+ character string used to sign `HttpOnly` session cookies and OBS overlay tokens (auto-generated on Render via `render.yaml`).
- **Google OAuth**: `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`  
  Authorized redirect URI: `https://<your-domain>/auth/callback/google`
- **GitHub OAuth**: `GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET`  
  Authorization callback URL: `https://<your-domain>/auth/callback/github`
- **Optional allowlist**: `ALLOWED_EMAILS` and/or `ALLOWED_GITHUB_USERS` (comma-separated). Leave blank to allow any signed-in user.

When OAuth is enabled, `/` and all camera/AI APIs require sign-in, while OBS connects without browser cookies using the per-user signed `obsToken` included in **Copy OBS URL**.

---

## Tiered Rate Limiting

Built-in fixed-window rate limits protect all routes (`X-RateLimit-*` & `Retry-After` headers, keyed by user ID when authenticated or IP via `trust proxy`):

| Tier | Routes | Default Limit | Env Override |
| --- | --- | --- | --- |
| Auth | `/login`, `/auth/*` | 30 req / 15 min | `RATE_LIMIT_AUTH_MAX` |
| AI / Vision | `/api/vlm/identify`, `/api/recognition/events` (POST), `/api/detect-frame` | 60 req / 1 min | `RATE_LIMIT_AI_MAX` |
| Mutations | `/api/overlay/{publish,seats,reset,config,token}`, `/api/templates/*` | 120 req / 1 min | `RATE_LIMIT_MUTATION_MAX` |
| Reads / SSE | Read `/api/*` (`300/min`), `/api/overlay/stream` (`60/min`) | 300 / 60 per min | `RATE_LIMIT_READ_MAX`, `RATE_LIMIT_STREAM_MAX` |

`/api/health` and static `/assets/*` stay exempt. Set `RATE_LIMIT_ENABLED=false` to disable.

---

## BYOK (Bring Your Own Key) — Client-Side AI Execution

The web app runs AI card detection **100% client-side from your browser** directly to your chosen provider (**OpenAI**, **Anthropic**, **Gemini**, custom OpenAI-compatible endpoints like OpenRouter/Groq/LM Studio, or local **Ollama**):

- **Zero Backend Key Access**: User API keys are never sent to, processed by, or stored in our backend (`POST /api/vlm/identify` and `POST /api/recognition/events` reject payloads containing `apiKey` with `400`).
- **Browser Memory by Default**: Keys default to **JavaScript memory** (cleared automatically on page reload), with optional user-selectable `sessionStorage` or `localStorage` storage.
- **Direct Provider Calls**: Detected hole-card frames are sent straight from the browser to the AI provider (`anthropic-dangerous-direct-browser-access: true` for Claude, `x-goog-api-key` for Gemini, Bearer auth for OpenAI/compatible, or local `127.0.0.1:11434` for Ollama). Only the lightweight card result (`{ cards, seatId }`) is synced to `/api/overlay/publish` for OBS.
