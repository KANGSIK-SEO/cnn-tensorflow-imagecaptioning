# cnn-tensorflow-imagecaptioning — Masterpiece Authenticity Reference Check · Art Authenticity Check

**https://cnn-tensorflow-imagecaptioning.vercel.app**

> On-device art authenticity checker: CNN style attribution, museum-collection matching and image captioning run entirely in the phone's browser with TensorFlow.js — no API key, no server, works offline. All on-screen guidance is shown in both Korean and English.

A web app that, when you put in a photo of a painting, has a CNN cross-check the style and museum collection **right on your smartphone**, and has image captioning describe the painting in Korean.
**No API key, server, or internet required** — the first time you open it, the app and model (about 12MB) are saved to your phone, and after that it works even in airplane mode.

> The result is **for reference only** and is not a certificate of authentication. For an actual transaction, consult a professional appraisal institution.

## What it does

| Feature | Technology | What it tells you |
|---|---|---|
| 1. Museum collection matching | CNN embedding (MobileNetV2 features → PCA 256 dimensions) + cosine similarity | Whether the photo is the same work as one in a museum collection (4,442 pieces). If the original is in a museum and the photo is being sold as "authentic," it's likely a reproduction |
| 2. Artist by style | CNN transfer-learning classification (15 artists) | How well it matches the style of the artist the seller claims (probability · rank) |
| 3. Painting description | Image captioning (CNN features → GRU decoder) | Era · culture · technique · subject (e.g. "This appears to be a 19th-century European oil painting depicting a landscape and trees") |

## Architecture

```
Photo ─▶ MobileNetV2 (ImageNet pretrained, frozen) ─▶ 1280 features ─┬─▶ PCA 256 → unit vector → similarity to 3,505 collection pieces
        public/models/backbone                                       ├─▶ Dense(15, softmax) → artist probability
                                                                     └─▶ cap_h0, cap_ctx ─▶ GRU decoder (word by word) → caption
                                                                         public/models/heads      public/models/decoder
```

- **On-device inference**: TensorFlow.js (`public/vendor/tf.min.js`, bundled in the app). The service worker (`public/sw.js`) saves
  all model files listed in `public/models/files.json` the first time it's opened. Add it to your home screen to use it like an app (PWA).
- **Photos are never sent anywhere** — all analysis happens entirely in the browser.

## Accuracy (tested on paintings not used in training)

Found in `metrics` of `public/models/meta.json`. Also shown at the bottom of the app screen.

| Item | Result |
|---|---|
| Top-1 correct artist identification (15 artists, 94 test paintings) | 66.0% |
| Correct within top-3 artist identification | 86.2% |
| "Out-of-training-scope" determination (top probability below 0.78) | Filters out 73% of 3,936 paintings outside the 15 artists; top-1 accuracy of what passes through is 88% |
| Caption era/culture/technique field correctness (after splitting Europe by country) | 63.7% |
| Original cross-check: a horizontally flipped photo of the same work finds the original as the #1 match (`verify.mjs`) | 8 out of 8 |

Limitations:
- The "unknown" determination doesn't catch everything. A different artist with a style similar to one of the 15 (e.g. an American portraitist similar to Gilbert Stuart) can be misattributed with high confidence.
- This is not a model for detecting elaborately hand-painted forgeries. The result is for reference only.
- Test-time augmentation (averaging multiple views) was tried but reduced accuracy (66.0% → 60.6%), so it is not used (`training/calibrate.mjs`).

## Installing on your phone (the "📲 Install as app" button at the top)

| Device/browser | When you press the button |
|---|---|
| Android Chrome/Samsung Internet/Edge, PC Chrome/Edge | The browser install prompt appears immediately (`beforeinstallprompt`) |
| iPhone/iPad | Since Apple blocks automatic installation, a 3-step guide is shown: "Share □↑ → Add to Home Screen → Add" |
| Default browsers on Chinese phones (Huawei, Xiaomi, Oppo, Vivo) | Guide to Menu → 添加到桌面 + if the icon doesn't appear, guide to turn on "Desktop shortcut (桌面快捷方式)" permission |
| In-app browsers like KakaoTalk, Instagram, Naver app, etc. | Installation not possible → KakaoTalk opens directly in the default browser, Android opens in Chrome, otherwise shows menu guidance/address copy |
| WeChat | Guide to ⋯ → Open in browser (在浏览器打开) |
| When already opened via the installed app | The button is hidden |

Device detection: `installPlatform` in `public/logic.js` — tested against real phone User-Agents (`tests/logic.test.js`). Button behavior: `public/install.js`.

## 2026-10-11 improvements (incorporating usage feedback)

| Feedback | Change made |
|---|---|
| The frame/wall takes up half the photo — the model sees the frame as part of the painting | When you pick a photo, an **area-to-analyze box** now appears (drag to move, resize by corners, arrow keys). Initially 6% is trimmed off the edges |
| It needs to be able to say "I don't know" | If the artist's top probability is below the threshold and no matching work exists in the collection, it shows **"painting outside the training scope"** first, with the artist bars dimmed. The threshold value of 0.78 was set from test paintings, not a guess (`training/calibrate.mjs`) |
| Italian Renaissance/Mannerism isn't in the data, so the era is judged 200 years too late | Added **938 European paintings from 1300–1699** (including Bronzino, bringing the total to 4,442), and split "Europe" in the caption into Italy/Flanders/Netherlands/Spain/France/England/German-speaking regions |

## Training data

Used only **public-domain (CC0) paintings** from the artwork DB (`data/art.db`) of [AITOOLLEARN-7-1](https://github.com/KANGSIK-SEO/AITOOLLEARN-7-1)
(the Metropolitan, Art Institute of Chicago, and Cleveland museums). 506 pieces for 15 artists + 3,000 paintings for captioning + 938 European paintings from 1300–1699 = 4,442 total.
Caption ground truth is a token sequence made by converting museum metadata (year, culture, technique, subject) into Korean words (`training/prepare_data.py`).

## Retraining

```bash
# 1) Download paintings + training views (full, horizontally flipped, 2 cropped views) + thumbnails — requires Python, Pillow, requests
python training/prepare_data.py --art-db ../AITOOLLEARN-7-1/data/art.db --captions 3000 --old-masters

# 2) Train + export — Node.js, TensorFlow.js (no native DLL needed since it uses the WebAssembly backend)
cd training && npm install && npm run train

# 3) Re-measure accuracy and the "unknown" threshold using the same view combination the app uses, and write to meta.json
node calibrate.mjs

# 4) Reload the exported model the same way the app does, to verify
node verify.mjs
```

If you change the model or app, you must bump both `CACHE` in `public/sw.js` and `CACHE_NAME` in `public/app.js` together, or old files saved on the phone won't update.

```bash
# Test the decision/sentence generation logic (public/logic.js)
node --test tests/*.test.js
```

## Brought over from team PRs (masterpiece recommendation chatbot AITOOLLEARN-7-1)

| PR | What was brought over |
|---|---|
| Youngmin Yoo #31 | Screen reader accessibility: `role`/`aria-live`/`aria-label`, notification in the result area |
| Youngmin Yoo #32/#107 | Follows the system theme and remembers when changed by button (`theme-init.js`, `light-dark()` tokens, two theme-color values) |
| Youngmin Yoo #33/#107 | Waiting indicator (three dots), shimmer skeleton while analyzing, respecting reduced-motion settings |
| Youngmin Yoo #34 | Layout for small screens 360px and below, tap targets of 44px or more |
| Youngmin Yoo #36/#160 | Service worker: pages go network-first→cache→`offline.html`, model/app files go cache-first. manifest `id`/`orientation`/`categories` |
| Youngmin Yoo #38 | Analysis timestamp `<time datetime>` in the result |
| Youngmin Yoo #39 | Common status message component (`setStatus(kind, ko, en)`: info/busy/success/warning/error) |
| Youngmin Yoo #40 | SEO/share preview meta (Open Graph/Twitter, canonical, PNG icon) |
| Youngmin Yoo #107 | Gallery-tone design tokens (warm paper color + terracotta accent), lazy/async/fade for thumbnails |
| Cheolho Oh #21 | One-shot check at startup that the model and data match each other (`Logic.validateAssets`) |
| Cheolho Oh #23 | Download: retry only on transient failures, total time budget (90 seconds) |
| Cheolho Oh #26 | Input photo validation (format, 30MB limit), not hanging on unusual input |
| Cheolho Oh #27 | Per-stage elapsed-time logging `stage=cnn run=3 latency_ms=91 ok=true` (photo content is never logged) |
| Cheolho Oh #29 | Error guidance includes "what to do next" and a retry button |
| Cheolho Oh #20/#24 | Tests covering both what should be blocked and what should pass through (`tests/logic.test.js`, GitHub Actions `test`) |

## Incident log

- **No response to photos right after the first deployment on 2026-10-11**: regenerator-runtime inside tf.min.js used `Function(...)` (eval), which was blocked by CSP (`script-src 'self'`),
  so TensorFlow.js never loaded at all. Fixed by pre-creating the global slot via `public/vendor/tf-shim.js` without loosening the CSP.
  Also fixed so that if a photo is submitted before the model is ready, it analyzes immediately once ready, and on failure shows the reason along with a retry button.
- **Old model mixed in with new app code (found during testing)**: the model files had a 1-hour browser cache header set, so after retraining the new app.js read the old meta.json.
  Fixed by setting the model to `must-revalidate` and having the service worker fetch with `cache: "reload"` when pre-caching.
- **Captioning took 7–9 seconds**: it was asynchronously awaiting the GPU result for each word, and the timer slipped by 1 second each time the screen was obscured. Fixed by synchronously reading a single number, bringing it down to about 0.1 seconds.

## Deployment

It's a static site, so there is no build. Importing this repository into Vercel uploads `public/` as-is, per `vercel.json`.

## License

- Painting images/metadata: CC0 public domain from each museum
- MobileNetV2 weights: Google, Apache 2.0 (TensorFlow Hub `imagenet/mobilenet_v2_100_224/feature_vector/3`)
- TensorFlow.js: Apache 2.0
