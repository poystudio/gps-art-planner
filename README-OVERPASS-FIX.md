# Overpass接続先のフォールバック修正

道路ネットワーク取得で `overpass-api.de: Connection refused` が発生した場合に備え、OSMnxのOverpass接続先を複数用意し、失敗時に順番に切り替える修正です。

## 変更点
- `overpass.kumi.systems`、`overpass-api.de`、`overpass.nchc.org.tw` を順番に試行（OSMnxが末尾に `/interpreter` を付けるため、設定値は `/api` まで）
- 1つの接続先が停止・混雑していても、次の接続先にフォールバック
- 取得済み道路ネットワークのインメモリキャッシュを6時間に延長
- 同時リクエストによるOSMnxのグローバル接続先設定の競合を避けるロックを追加
- Render環境変数 `OVERPASS_ENDPOINTS` で接続先リストを上書き可能

## 適用
ZIPを展開して既存GitHubリポジトリのファイルを置き換え、コミット・プッシュしてください。

```powershell
git add .
git commit -m "Add Overpass endpoint fallback"
git push
```

Renderが自動デプロイしたら、同じ場所・距離で再度ルート生成してください。

## 任意の環境変数
通常は設定不要です。接続先を変更したい場合だけ設定します。

`OVERPASS_ENDPOINTS`

値の例：

```text
https://overpass.kumi.systems/api,https://overpass-api.de/api,https://overpass.nchc.org.tw/api
```

## 注意
これは公開Overpassサーバーの一時的な停止・混雑への耐性を上げる対策です。外部サービス側の障害がすべて解消される保証はありません。大量アクセスを避け、同じ地域の再取得を減らしてください。
