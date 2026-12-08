# AI作業ガイド — 起動・準備（Codex / ChatGPT）

作成日：2026-12-07。起動機能の参照用。研究状態の正本ではない。Git登録・GitHub反映済み。

## 最初に読むもの
研究カタログ `Miyashou-Mossan/research-miyamoto-catalog` の `CHAT_BOOTSTRAP.md` に従う。原則 `CURRENT_STATE.yaml` → `MAINLINE_ASSET_INDEX.csv` → `FUNCTION_LINEAGE.yaml` → `CATALOG_INDEX.md`。判断・変更・承認待ちは `STATUS_RULES.yaml`、`DECISION_QUEUE.yaml` も確認。派生情報や旧資産は必要時のみ。現在状態はMemoryや本書だけで確定しない。アクセス不可なら明示し、必要な正本だけを要求する。

## 対象と境界
起動から折り指定可能になるまで。ROS Noetic / Ubuntu 20.04.6、Fake Controller。折り探索・把持・紙Collision・TF/TCP校正・モデル・Golden・実機動作は変更対象外。人のRViz最終確認と実機Execute許可を維持。現在の研究Stage・NEXT ACTIONを起動改善の完了によって上書きしない。

## 参照ルーティング
ROS root: `~/catkin_ws`。以下はその配下 `src/origami_grasp_bridge/` からの相対パス。

| 質問・作業 | 最初に見るファイル |
|---|---|
| 通常の起動・操作 | `docs/origami_startup/README.md`（ROS root基準、配置案） |
| 一括起動 | `launch/origami_environment.launch` |
| ロボット環境 | `launch/robot_environment.launch` → `launch/test7_environment.launch` |
| 通信環境 | `launch/unity_connection.launch` → `ros_tcp_endpoint/launch/endpoint.launch` |
| 診断・異常判定 | `scripts/check_origami_environment.py` |
| 検証根拠・限界 | `docs/origami_startup/VALIDATION.md`（ROS root基準、配置案） |
| Unity接続・Scene | `~/20230214OrigamiSim/Assets/Scenes/SampleScene.unity`、`Assets/Resources/ROSConnectionPrefab.prefab` |

`test7_environment.launch` は既存入口で他Launchからも参照されるため維持。新規wrapperはincludeを使用。`use_rviz` は既定true、`tcp_ip` は既定127.0.0.1、`tcp_port` は既定10000（通信・統合Launch）。Endpointソースは `~/catkin_ws/src/ROS-TCP-Endpoint`（symlink先 `~/cobotta_src/ROS-TCP-Endpoint`）。Unity Editor 2020.3.25f1、`~/Unity/Hub/Editor/2020.3.25f1/Editor/Unity`。Connector/Endpoint v0.7.0。

## 最小確認コマンド
```bash
cd ~/catkin_ws
source devel/setup.bash
printf 'ROS_MASTER_URI=%s\n' "$ROS_MASTER_URI"
git log -1 --oneline
git status --short -- src/origami_grasp_bridge/launch src/origami_grasp_bridge/scripts/check_origami_environment.py docs/origami_startup
rosrun origami_grasp_bridge check_origami_environment.py
```
既存Masterを確認してから診断する。上記は必要なものだけ実行。Git保存の直前には対象外の既存変更を保護するため全体のstatusも確認する。Codex sandboxでROS接続が拒否された実績あり。その場合はモック/静的検証と通常端末での実環境検証を分け、権限解除や既存環境変更を勝手に行わない。

診断は必須6項目と任意4項目。exit 0/1/2 = 必須成立/必須不成立/CLIエラー。`PASS OVERALL` はUnity通信・実機安全を保証しない。TCP socket数はPC全体であり通信相手の特定不可。紙面Topic `/origami/active_paper_pose_history_unity` は `geometry_msgs/PoseArray`、確認時 frame_id `unity_world`、67点（ケース依存）。

## クレジット・コンテキスト節約ルール
1. 所定の正本参照は省略しない。同一セッションで確認済みかつ更新がない資料は再取得しない。長い正本は必要なキー・関連行へ絞るが、現在状態・制約の把握に必要な範囲は読む。
2. まず対象ファイルを特定し、`rg -n`、`sed -n`、`git diff -- <対象>`、未追跡ファイルの限定読取を使う。全リポジトリ・全ログの探索は必要になった場合だけ。
3. 軽量なローカルコマンドで判定できる作業は通常端末へ。Codexは実装・複数ファイルの依存調査・テスト作成などに限定。ChatGPTは判断・設計・評価・承認の整理を担当。
4. Codexへの依頼は対象、目的、許可範囲、禁止事項、合格条件を短く明記。必要な静的/モック検証を一回の依頼にまとめる。複雑な変更や危険操作は分割し承認を維持する。
5. 報告は `STATUS / CHANGED_FILES / TESTS / FAILURES / LIMITATIONS / NEXT` の6項目。成功時は要約・差分のみ。失敗時のみ関連ログ抜粋、必要なら全ログのパス。原則10〜20行程度、必要な根拠は省かない。
6. 次チャットへは正本の参照先・commit・作業結果・未検証事項・次の一手だけを渡す。巨大な会話ログや過去コードをコピーしない。実行前に正本の更新を確認する。

上記は入力/出力と不要な探索を減らす施策。実際のクレジット削減率は未測定で、プランやモデルに依存する。

## 安全・Git境界
読み取り専用の調査は可。承認済み対象以外を変更しない。既存の未コミット/未追跡ファイルを保持。git add/commit/push/stash/reset、ノード停止・再起動、実機Executeは明示的承認なしに行わない。ROS Master分離はTopic/Service/Parameterの分離であり、ファイル/CPU/ネットワーク等は共有。検証時の11312は一時的な試験用で通常起動仕様ではない。

## Codex用短縮依頼の例
```text
目的：起動診断の指定項目を確認する（変更なし）。
入口：docs/origami_startup/AI_GUIDE.md と研究カタログ CHAT_BOOTSTRAP.md の所定正本。
対象：src/origami_grasp_bridge/scripts/check_origami_environment.py の該当関数のみ。
条件：読み取り専用。既存ROS/実機/Gitを変更しない。
合格：根拠行と判定を示す。STATUS / CHANGED_FILES / TESTS / FAILURES / LIMITATIONS / NEXT の要約を返す。
```

## 自動参照への登録案（次工程）
既存の `AGENTS.md` を先に確認する。上書きせず、ROSリポジトリの既存指示に次の短い参照を追加する案：

> 起動・準備関連のタスクは `docs/origami_startup/AI_GUIDE.md` を参照。研究状態・方式の判断は研究カタログ `CHAT_BOOTSTRAP.md` の正本参照順序に従う。対象外変更や実機実行をしない。必要なファイルとログだけを読む。

ChatGPTは研究カタログの `CATALOG_INDEX.md` / `MAINLINE_ASSET_INDEX.csv` から本資料と対象ソースを辿れるようにする案。既存の `CHAT_BOOTSTRAP.md` の優先順位・必須参照順序は変更しない。研究カタログへの登録状態は現在の正本で確認する。
