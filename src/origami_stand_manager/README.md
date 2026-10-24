# Origami Stand Manager — 操作・再現手順

更新日：2026-10-24  
状態：**開発機能（主要な切り替え試験済み）**。研究のGeneric PipelineのCURRENT_COREへの昇格を意味しない。

## 1. 目的と適用範囲

Unity EditorからSTLを選び、ROS MoveIt Planning Scene内の `paper_stand` とUnity Sceneの表示Mesh／MeshColliderを同じSTLに更新する。現在のシステムは **単一STL切り替え方式**であり、作品単位の上下2部品管理・自動位置合わせは未実装。

- 対象操作：Unityの `Tools > Origami > Stand Manager` → `Refresh STL List` → STL選択 → `Apply Stand`。
- **UnityはPlayモードにしない**。ロボット実機実行中は切り替えない。
- 切り替え成功後、必要に応じてUnity Sceneを保存する。検証用STLを選択した状態でSceneを保存しない。
- 初期の検証で使用した元モデルの上面はROS `world` の Z=0.107 m。新方式の目標Z=0.108 m（COBOTTA土台上面Z=0.022 mから86 mm）は**設計合意済みだが未実装**。X/Y/回転キャリブレーションも未実装。現行実機検証済み環境を書き換えない。

## 2. 環境・Git基準点

| 対象 | パス・バージョン | 検証時のGit基準点 |
|---|---|---|
| ROS | Ubuntu 20.04 / ROS Noetic、`~/catkin_ws` | ブランチ `mycobot-contact-boundary`、`31777f2` |
| ROSパッケージ | `~/catkin_ws/src/origami_stand_manager/` | `31777f2` |
| Unity | Unity 2020.3、`~/20230214OrigamiSim` | ブランチ `test9-coordinate-visualization`、`6557a6be` |
| 入力STL | `~/origami_stands/` 直下 | **Git管理外**。利用者が別途用意する |
| Unity対象 | `SampleScene` の `base_up_unity_v2/default` | MeshFilter、MeshColliderを更新 |

### ROS側の主要ファイル

- `srv/SetOrigamiStand.srv` — 要求 `stand_name`、`sha256`、応答 `success`、`applied_stand`、`applied_sha256`、`message`。
- `scripts/origami_stand_service.py` — SHA256と名前を検証し、Planning Sceneの `paper_stand` を更新。
- `scripts/origami_stand_client.py` — Unityから呼ぶROS Serviceクライアント。
- `scripts/run_stand_client.sh` — Unity Editorからのサブプロセス用ROS環境読み込み。
- `CMakeLists.txt` / `package.xml` — ROSパッケージ定義。

### Unity側の主要ファイル

- `Assets/Editor/StandModel/OrigamiStandManagerWindow.cs` — 操作画面。
- `Assets/Editor/StandModel/StandApplyCoordinator.cs` — 切り替えの順序制御。
- `Assets/Editor/StandModel/StandApplyBridge.cs` — STL準備、SHA256、ROS呼出し。
- `Assets/Editor/StandModel/StandSceneApplier.cs` — 対象オブジェクトとMesh Asset、MeshFilter／MeshCollider更新。
- `Assets/Scripts/StandModel/StlMeshLoader.cs` — STLをUnity Meshへ読み込み。
- `Assets/Scenes/SampleScene.unity` と `Assets/StandModels/Generated/base_up_1e9e6ee9e120f405a5c751b5e2fdf809f9e95875c8b1ed398a2d06d97827626d.asset`（および`.meta`）— 元モデルへの参照を保存。

**UnityのSceneとMesh Assetの `.meta`（GUID参照）をセットで保持すること。**

## 3. 入力STLの準備

現在の実装は `~/origami_stands/` **直下**の `.stl` / `.STL` を選択する。ファイル名の扱いはService側制限に従う。サブフォルダ単位の作品管理は未実装。

検証時の基準STL：

```text
~/origami_stands/base_up.STL
SHA256: 1e9e6ee9e120f405a5c751b5e2fdf809f9e95875c8b1ed398a2d06d97827626d
Binary STL: 3504 triangles / 10512 vertices
```

元STLはGit保存済みではないため、復元先PCに同じ内容を配置する必要がある。確認コマンド：

```bash
sha256sum ~/origami_stands/base_up.STL
```

検証専用の `stand_shape_test.STL` は元モデルのCADローカルX/Zを80%にした派生物。**物理形状・上面位置の適合性や安全な運転を保証しない**。STL自動上面判定、モデルごとの座標合わせは次工程。

## 4. 起動手順

### 4.1 ROS・MoveItの起動

環境を読み込む：

```bash
cd ~/catkin_ws
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash
```

研究環境で既に利用しているMoveIt起動手順を実行する。検証時の候補は以下：

```bash
roslaunch origami_grasp_bridge test7_environment.launch
```

※上記launchの利用可否は作業先の構成で確認すること。起動済みのROS Master／MoveItがある場合は二重起動しない。

別のターミナルで確認：

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash
rosnode list | grep move_group
rosservice list | grep get_planning_scene
```

### 4.2 Stand Manager Serviceの起動

別ターミナルで：

```bash
cd ~/catkin_ws
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash
rosrun origami_stand_manager origami_stand_service.py
```

別ターミナルで起動確認：

```bash
rosservice list | grep origami_stand_manager
```

期待するService名：`/origami_stand_manager/set_stand`。Serviceターミナルは開いたままにする。

### 4.3 Unity EditorからApply

1. Unity 2020.3で `~/20230214OrigamiSim` を開き、`SampleScene` を確認。
2. **Playモードにしない**。
3. `Tools > Origami > Stand Manager` を開く。
4. `Refresh STL List` を押し、`base_up.STL` などを選ぶ。
5. `Apply Stand` を押す。
6. Consoleの `[STAND MANAGER] APPLY PASS` を確認し、Inspectorで `base_up_unity_v2/default` のMeshFilterとMeshColliderが同じMeshを参照しているか確認。
7. ROS Planning Sceneの `paper_stand` を読み取り、想定形状と一致するか確認。**表示だけで安全判断しない**。

Service停止時はApply失敗として通知され、検証ではUnity側の旧Meshが維持された。ただし更新途中の通信断を含む全障害での原子性は未保証。

## 5. 現行の安全・保全上の注意

- **実機ロボットの実行は禁止（検証用STLをロードした状態）**。RVizの最終確認、実機Execute許可は引き続き人間が行う。
- 既存 `origami_collision_scene.py`、Generic Pipeline、Vacuum関係の開発コードは本機能の導入で変更しない。
- Serviceは期待する4つのWorld CollisionObject（`paper_stand`、`ground`、`cobotta_mount`、`mycobot_mount`）を前提とし、不一致を拒否する実装。追加の障害物がある構成への適用は別途検討が必要。
- ROS再起動後の同期、ROS更新途中の接続断、ロボット動作中の更新防止、変更後のVacuum動作、Collisionの実運用安全性は**未検証**。
- Stand ManagerのコードとUnity SceneはGit保存済みだが、**研究CatalogのCURRENT_COREへの登録・昇格は行っていない**。

## 6. 検証結果と次回課題

試験の詳細は `VALIDATION_RECORD_2026-10-24.md` を参照。

次回検討：作品のSTL管理方法、紙台上面Z=0.108 mへの自動合わせ（現行上面Z=0.107 mとの差+1 mm）、X/Y/回転方向のキャリブレーション。`base.STL` は現時点の単一STL切り替え機能には必須としないが、下側部品がロボットの衝突領域に入る場合はCollision追加要否を別途評価する。

## 7. 再現性チェック

- Gitコミット：ROS `31777f2`、Unity `6557a6be`。
- 入力STL `base_up.STL` のSHA256が一致すること。
- ROS Master / MoveIt / Stand Manager Serviceが起動していること。
- `SampleScene` のGUID参照先Mesh Assetが存在すること。
- `Apply Stand` の結果ログと、Unity Inspector／ROS Planning Sceneの**両方**を確認すること。
