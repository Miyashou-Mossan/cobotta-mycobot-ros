# 折り紙ロボット研究環境 — 起動・操作手順

作成日：2026-12-07／対象：研究用PC Hiroshige（Ubuntu 20.04.6、ROS Noetic、Unity 2020.3.25f1）
状態：起動・診断の実機PC上の Fake Controller 検証済み。Git登録・GitHub反映済み。研究状態は研究正本を参照。

## 1. 目的と範囲
ROS・MoveItとUnityを起動し、折り動作を指定できる状態にする。対象はシミュレーション準備まで。軌道探索、紙の物理的な折り成立、実機実行の手順ではない。研究全体の現在状態はカタログの `CHAT_BOOTSTRAP.md` → `CURRENT_STATE.yaml` など所定の順序で確認する。本書は起動操作の説明であり研究状態の正本ではない。

## 2. 通常起動（既存ROS環境が停止している場合）

### 2.1 起動前の確認
```bash
source ~/catkin_ws/devel/setup.bash
printf 'ROS_MASTER_URI=%s\n' "$ROS_MASTER_URI"
ss -ltnp | grep -E ':(11311|10000)[[:space:]]'
pgrep -ax Unity
```
通常は ROS Master が `http://localhost:11311`（または同等のローカルアドレス）であることを確認する。ポートやUnityプロセスが既に存在する場合は、所有者・用途を確認してから進む。既存の研究環境を停止したり重複起動したりしない。grep/pgrep の出力なしは未検出を意味する。別PC・別ROS Masterの利用はこの通常手順の対象外。

### 2.2 ROSと通信環境の一括起動
ターミナル1：
```bash
source ~/catkin_ws/devel/setup.bash
roslaunch origami_grasp_bridge origami_environment.launch
```
このターミナルを維持する。ROS Master がなければ roslaunch が起動する。MoveIt、RViz、基本Collision、paper_center TF、Endpoint が起動する。既定は Fake Controller、Endpoint は 127.0.0.1:10000。

### 2.3 Unityを起動する
ターミナル2：
```bash
"$HOME/Unity/Hub/Editor/2020.3.25f1/Editor/Unity" \
  -projectPath "$HOME/20230214OrigamiSim"
```
Unity Hub経由の起動も従来どおり可能。`Assets/Scenes/SampleScene.unity` を確認する。ROSConnectionのIP `127.0.0.1`、port `10000`、Connect On Start 有効を確認する。確認だけでよければ設定を保存し直さない。Unityを二重起動しない。

### 2.4 正常性の確認
ターミナル3（ROS起動と同じMasterを使用）：
```bash
source ~/catkin_ws/devel/setup.bash
rosrun origami_grasp_bridge check_origami_environment.py
ss -ltnp | grep ':10000'
```
必須6項目の PASS、Fake Controller、総合PASSを確認する。Endpointが稼働し、127.0.0.1:10000で待機していることを別途確認する。RVizの画面も確認する。異常があればPlayしない。

### 2.5 UnityをPlayし、通信を確認する
Playを押し、Consoleに通信エラーがないか確認する。次のコマンドで接続を確認する。
```bash
rosrun origami_grasp_bridge check_origami_environment.py
ss -tnp | grep ':10000'
rostopic info /origami/active_paper_pose_history_unity
```
同一PCでUnityとEndpointのTCP接続が成立すると通常 ESTABLISHED が2 socket（1接続の両端）になる。`ss`のプロセスとTopicのPublisher `/unity_endpoint` を確認する。総合PASSだけでは通信成立を意味しない。ここまで正常なら折り動作の指定へ進める。後続の研究処理は研究正本を参照する。

## 3. 用途別の操作

以下は同じROS Master上で既存ノードと重複しない場合に使用する。ターミナルごとに `source ~/catkin_ws/devel/setup.bash` を実行する。

| 用途 | コマンド |
|---|---|
| 一括起動（標準） | `roslaunch origami_grasp_bridge origami_environment.launch` |
| RVizなし | `roslaunch origami_grasp_bridge origami_environment.launch use_rviz:=false` |
| ロボット環境のみ | `roslaunch origami_grasp_bridge robot_environment.launch` |
| 通信環境のみ | `roslaunch origami_grasp_bridge unity_connection.launch` |
| 従来のロボット環境 | `roslaunch origami_grasp_bridge test7_environment.launch` |
| 一括診断 | `rosrun origami_grasp_bridge check_origami_environment.py` |

既定のIPとportは同一PC用。必要時のみ `tcp_ip:=... tcp_port:=...` を指定する（統合または通信Launch）。別PCへの開放や `0.0.0.0` は通常不要であり、接続範囲が広がる。変更する場合は管理者と確認し、Unity設定・ネットワークも整合させる。別アドレスへの接続試験は未実施。

## 4. 停止・再開

- UnityのPlay停止・再開、Editorのみの終了・再起動はROSを維持したまま可能。再開後は通信と必要なデータの再受信を確認する。
- 全体終了時はUnityのPlayを停止し、必要に応じてEditorを通常終了する。自分が起動した統合Launchのターミナルで Ctrl+C。共有Masterや別研究のターミナルを停止しない。意図しないScene/RViz設定変更を保存しない。
- ROS側の再起動が必要なら、影響対象・復元手順を先に確認する。自動復旧機能はない。

## 5. 診断結果の見方

| 表示 | 意味・対応 |
|---|---|
| `PASS OVERALL` / exit 0 | 必須ロボット環境6項目が成立。Unity接続や安全性の保証ではない。 |
| `FAIL OVERALL` / exit 1 | 必須条件に異常。FAIL項目を確認し、原因を特定するまで先に進まない。 |
| exit 2 | 引数の誤り。`--help` で確認する。 |
| `INFO RViz: not running` | RVizを省略した場合は正常。通常の可視化作業なら起動設定を確認。 |
| `INFO Endpoint: not running` | ロボット環境のみなら正常。通信が必要なら、既存ノード・ポートを確認した上で通信Launchを起動。 |
| `TCP LISTEN: 0 socket(s)` | 指定portに待機ソケットがない。Endpointログ・ポート設定を確認。 |
| `TCP ESTABLISHED: 0 socket(s)` | 未接続。UnityのPlay、接続先、Consoleを確認。 |
| `TCP ESTABLISHED: 2 socket(s)` | 同一PCで1接続の両端が数えられている可能性。相手は `ss -tnp` で確認。 |

必須診断：ROS Master、Fake Controllerパラメータ、MoveIt Servicesの登録、SRDFのPlanning Group定義、paper_center TF、基本Collision Object名。任意情報：RViz、Endpoint、TCP LISTEN、TCP ESTABLISHED。
診断は読み取り専用（自身の一時ノード登録・購読・取得サービスの呼出しを含む）。IK/FK・衝突判定サービスの実行、Collisionの形状・配置、実機の安全性は評価しない。

## 6. 異常時の最小限の確認

| 症状 | 最初に確認すること |
|---|---|
| パッケージが見つからない | `source ~/catkin_ws/devel/setup.bash`、`rospack find origami_grasp_bridge` |
| Masterに接続できない | `echo "$ROS_MASTER_URI"`、起動ターミナルのログ、ポート |
| Endpointが起動しない | `ss -ltnp \| grep ':10000'`、Endpointログ（ポート競合） |
| Unityが接続できない | Scene、ROSConnection設定、Play、Console、待機IP・port |
| 紙面データがない | Topic登録、折り動作後の送信操作、対象Master |
| TF・Collision等がFAIL | 診断表示と起動ログを確認。期待値を緩めてPASSにしない。 |

原因不明時は、FAIL行・関連ログの末尾・現在Master・実行コマンドだけを先に共有する。必要に応じて関連ソースを追加取得する。全ログを毎回貼らない。

## 7. 開発者向け参照

- `AI_GUIDE.md`：Codex/ChatGPTの作業入口、ファイルの責務、最小参照手順。
- `VALIDATION.md`：2026-12-07の動作検証と評価範囲。
- 実装の最新状態はGit管理ソースおよび研究正本を優先する。環境・安全条件・探索方式の変更は理由・選択肢・影響を提示し、承認後に実施する。
