# GPS Art Planner: Overpass障害対策 v2

## 今回の修正

- Overpass接続先を現在の公開インスタンス情報に合わせて整理。
- `overpass.kumi.systems` は `overpass.private.coffee` と同じ運営元の旧ホスト名のため、二重登録を廃止。
- 名前解決できなかった `overpass.nchc.org.tw` を削除。
- `maps.mail.ru/osm/tools/overpass/api` を追加。
- HTTP 200でもOverpass内部エラーHTMLを返すケースを、OSMnxの例外としてフォールバック対象にする。
- 取得した徒歩グラフをGraphMLで `/tmp/gps-art-planner-graphs` に保存。次回同じ中心・半径ならOverpassに接続せず再利用。
- 既存のインメモリキャッシュを24時間に延長。
- OSMnxのHTTPキャッシュも同じ一時領域に保存。

## 反映手順

既存リポジトリのファイルをこのZIPの内容で置き換え、コミット・プッシュしてください。

```powershell
git add .
git commit -m "Improve Overpass fallback and graph cache"
git push
```

Renderは自動再デプロイします。環境変数の追加は不要です。

## キャッシュについて

Render Freeの `/tmp` は一時領域です。サービスが再起動・再デプロイされると消える可能性があります。したがって、これは同じ稼働インスタンス内での再利用を目的としたキャッシュであり、永続保存ではありません。

## 接続先

- `https://maps.mail.ru/osm/tools/overpass/api`
- `https://overpass.private.coffee/api`
- `https://overpass-api.de/api`

公開Overpassサーバーは共有サービスです。全接続先の可用性を保証するものではありません。
