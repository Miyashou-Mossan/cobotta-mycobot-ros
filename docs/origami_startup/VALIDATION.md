# 起動・準備機能の検証記録 — 2026-12-07

状態：ユーザー提供の実行ログとCodex報告に基づく検証記録。Git登録・GitHub反映済み。研究全体のStage 3完了を意味しない。

## 変更範囲
ROS root `~/catkin_ws`、実装対象は `src/origami_grasp_bridge/` 以下。
- 新規 `launch/robot_environment.launch`、`launch/unity_connection.launch`、`launch/origami_environment.launch`。
- 既存 `launch/test7_environment.launch`：use_rviz引数の追加・demo.launchへの転送（既定true）。
- 新規 `scripts/check_origami_environment.py`（実行権限755）。最終SHA-256（Codex報告）：`fb1a79b53e2455d450ebde4639648f67e8cb050c0ac6ae495580601d25e2f990`。
- Unityコード変更なし。既存localhost設定とEditorを利用。Editor版はProjectVersion.txtで2020.3.25f1を確認（旧資料の2020.3.26f1と区別）。
- 実装開始時のローカルROS commit `b6757cd0ebe979f0f3ad4c57104c7fe0581f1164`（branch mycobot-contact-boundary）。他の未保存変更あり。起動機能はcommit e9188ca、AI参照ルールはcommit 3bee7e3に保存済み。既存変更を同時に保存しない。

## 確認済み仕様
診断の必須条件：Fake Controllerパラメータ `moveit_fake_controller_manager/MoveItFakeControllerManager`、サービス `/compute_ik` `/compute_fk` `/check_state_validity` `/get_planning_scene`（登録確認）、SRDFルート直下に `cobotta_arm` `mycobot_arm` `dual_arm`、TF world→paper_center (0.260,-0.070,0.107) m / RPY (0,0,π/4) rad、基本Collision `ground` `cobotta_mount` `mycobot_mount` `paper_stand`。TFの許容差は各成分0.0001 m、各RPY角0.001 rad。追加group/objectは許容。既定タイムアウト3秒/操作（全状況での壁時計上限は保証しない）。TCPポート優先順位：CLI `--tcp-port` → 検出Endpointのprivate parameter → 10000。

## 検証結果
| 試験 | 結果・根拠 |
|---|---|
| Workspaceのみsource | クリーンシェルでROS1/Noeticとパッケージ・コマンドを確認 |
| Launch静的検証 | XML、--nodes、--dump-params、use_rviz切替、IP/port上書き PASS（Codex報告） |
| 診断静的・モック | 必須不成立、追加Collision、Endpoint任意、匿名名・名前空間、SRDF定義/参照区別、NaN/inf拒否・exit2 PASS（Codex報告） |
| 診断実環境・修正後 | 既存Master PID5084、必須全PASS、exit0、追加紙Collision許容 |
| Endpoint個別起動 | /unity_endpoint、127.0.0.1:10000、LISTEN1、Master PID5084維持 |
| Unity直接起動 | 正しいプロジェクト起動をユーザー確認 |
| 統合起動 | 試験Master 11312 PID19977、RViz・Endpoint・基本環境 PASS、既存11311もPASS |
| Unity接続 | Unity PID19195 ↔ Endpoint PID20006、ESTABLISHED2、Topic登録 |
| 紙面データ受信 | /origami/active_paper_pose_history_unity、PoseArray、unity_world、67点、全数値有限、stamp0 |
| Play停止 | LISTEN1維持、ESTABLISHED0、ROS Master PID19977維持 |
| Play再開 | ESTABLISHED2、新規接続元port60376、Unity PID19195 / Endpoint PID20006 維持 |
| 再接続後データ | 67点・unity_world・全数値有限 PASS |
| Editor再起動 | Unity PID21078、Endpoint PID20006 / Master PID19977維持、ESTABLISHED2、再取得67点・全数値有限 PASS |
| RVizなし統合起動 | use_rviz:=false、Master PID21501、RVizなし、Endpoint稼働、必須PASS・exit0 |
| 既存環境復元確認 | Master PID5084、既存RViz・研究ノード・追加cobotta_t0_full_paper_collision維持、必須PASS・exit0、11312/10000解放 |

検証時はROS Masterを11311と11312に分離し、試験用Endpointのみ10000を使用。既存研究ノードへの新規Unityデータ送信を回避。試験環境を終了し、元のEndpoint未起動状態に復元。既存ノード内部データの完全一致は未確認。実機動作・Executeは対象外。

## 改善効果（代表手順の比較）
- 起動の代表操作工程：8→5（37.5%減）。ROS環境設定、ロボット起動、通信側設定、Endpoint起動、Hub起動、プロジェクト選択、Scene確認、Play → ROS環境設定、統合起動、Unity直接起動、Scene確認、Play。
- ROS起動関連コマンド：4→2（50%減、各ROSターミナルでsourceを1回と仮定）。ROS起動ターミナル：2→1。診断・事前確認・ターミナル開設・折り指定はこの数に含めない。従来もWorkspaceのみsource可能だったため、別個の成果として二重計上しない。
- 必須6＋任意4の計10状態項目を1診断コマンドに集約。従来の診断コマンド数が一定でないため削減率は未算出。
- UnityのPlay/Editor再起動時にROS再起動0回（今回の試験）。従来との差の実測ではなく、独立性を維持した証拠。
- これらは手順の比較と実行ログの結果。ユーザーの実操作時間、初心者成功率、実クレジット量、CPU・メモリ削減は未測定。

## 未検証・制約
- 独立したrobot_environment.launchのみのランタイム試験（統合経由の起動は確認済み）。旧Launch直接起動の回帰は静的確認。
- 別PC・非localhost・port上書きのランタイム、ポート競合/重複起動時の異常系ランタイム、全般的なタイムアウト保証。
- 全67点の一致・幾何学的妥当性、紙面変換後の軌道生成、衝突安全性、実機動作。
- Gitへの保存・GitHubへの反映は完了。カタログへの登録状態は研究正本を参照する。最新正本を読み、起動改善の項目だけを追記・更新する。既存Stage/NEXT ACTION/Goldenを変更しない。
