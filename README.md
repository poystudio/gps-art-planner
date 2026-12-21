# GPS Art Planner (MVP)

言葉からWikimedia Commonsの画像を検索、またはPNG/JPEGをアップロードし、画像の最大外側輪郭を抽出して、OpenStreetMapの徒歩道路ネットワークに沿った周回ルートを生成する試作Webアプリです。GPXをダウンロードできます。

## 機能

- Wikimedia Commons画像検索（APIキー不要）
- PNG/JPEGアップロード（最大8MB）
- OpenCVによる二値化・最大外側輪郭抽出
- OSMnxによる徒歩ネットワーク取得
- NetworkXによる輪郭上のスナップ点間の最短経路接続（道路の重複通行を許可し、重複回数にペナルティ）
- Leaflet地図表示、GPX出力

## 制約・注意

- 画像処理は「明るい背景に暗い単一シルエット」を想定しています。写真、複雑なイラスト、複数の独立した輪郭には弱いです。
- 現在は最大の外側輪郭1本だけを使用します。線画の細線化や複数輪郭の編集UIは未実装です。
- ルートは道路ネットワーク上の最近傍ノードをつなぐ近似方式です。道路の重複通行を許可し、輪郭再現度・指定距離・道路重複の少なさを評価して候補を選びますが、厳密な最適解を保証するものではありません。
- OSMデータに歩道・通行可否が正しく登録されていない場合があります。私有地、通行止め、歩行者通行不可の道路が含まれる可能性があります。現地確認が必須です。
- OSMnxはOverpass API等へアクセスします。連続した大量リクエストは避けてください。
- Render Freeはスリープ、メモリ・CPU制限、再起動、エフェメラルファイルシステム等の制約があります。試験利用向けです。
- 画像の作者・ライセンスを候補ごとに確認してください。画像の利用条件は各ファイルの掲載ページに従ってください。

## ローカル実行

Python 3.11を推奨します。

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

ブラウザで http://127.0.0.1:8000 を開きます。

## Renderへのデプロイ

1. このプロジェクトをGitHubの新しいリポジトリにpushします。
2. https://dashboard.render.com/ にログインし、New > Web Serviceを選択します。
3. GitHubリポジトリを接続します。
4. 以下を設定します（`render.yaml`が認識される場合は自動入力されます）。
   - Runtime: Python 3
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - Instance Type: Free
5. Deployを実行します。
6. `https://<service-name>.onrender.com/health` が `{"status":"ok"}` を返すことを確認し、トップページを開きます。

Render FreeのWeb Serviceは15分間アクセスがないとスリープし、次回アクセス時に起動待ちが発生します。また、ローカルファイルは再起動・再デプロイ等で失われます。本アプリはデータを永続保存しない設計です。

## GitHubへpushする例

```bash
git init
git add .
git commit -m "Initial GPS Art Planner MVP"
git branch -M main
git remote add origin https://github.com/<your-account>/gps-art-planner.git
git push -u origin main
```

## ライセンス・クレジット

- 地図データ: © OpenStreetMap contributors
- 画像検索: Wikimedia Commons。各画像のライセンス・作者情報は個別に確認してください。


### Wikimedia Commons API

RenderのEnvironmentに `WIKIMEDIA_CONTACT` を設定してください。値は連絡可能なメールアドレス、またはプロジェクトの公開URLにします。画像取得時はCommons APIからサムネイルURLを再取得し、トラッキング用 `utm_*` パラメータを除去して取得します。


## Route generation improvements (fix3)

- Pedestrian routing now uses an undirected copy of the OSM walk graph to tolerate one-way tagging artifacts.
- Only the largest connected component is used for route planning.
- The Overpass query radius is calculated from the largest attempted shape scale (2–8 km bounds) rather than a fixed 1.5–3 km radius.
- More shape scales are tested, and failed generation returns diagnostic counts and query radius.

Note: undirected routing is a planning approximation. Verify pedestrian access, private paths, gates, and local restrictions before walking.


## Geocoding improvements (fix4)

- Replaced the OSMnx default geocoder call with explicit provider fallback: Photon → Open-Meteo Geocoding → Nominatim.
- Photon is preferred for specific places such as railway stations; Open-Meteo is a backup for cities and towns.
- Geocoding results are cached in process memory for 7 days.
- Nominatim is used only as a last resort, with a descriptive User-Agent and at least one second between requests.
- The location field also accepts direct `latitude,longitude` input (for example `35.3190,139.5500`), bypassing geocoding providers.

If a station name cannot be resolved by Open-Meteo, use a nearby city/town name or enter coordinates directly.


## v5: HTTP 500 (KeyError: no_connected_loop) 修正

ルート候補が見つからない場合の失敗カウンター初期化に不足があり、
`failures["no_connected_loop"]` の加算時に KeyError が発生していました。
`no_connected_loop` を初期化し、カウンター更新も `.get()` を使う形に修正しています。

これにより、該当ケースはHTTP 500ではなく、既存のHTTP 422による
「道路データは取得できたが輪郭ルートを作れない」という診断メッセージになります。
