# Origami Stand Manager — 検証記録（2026-10-24）

## 1. 試験の位置付け

目的：Unity EditorのSTL選択からROS Planning SceneとUnity Sceneへの反映、および復元・代表的な失敗時の状態保持を確認する。

対象：ROS `31777f2`（ブランチ `mycobot-contact-boundary`）、Unity `6557a6be`（ブランチ `test9-coordinate-visualization`）。

研究上の区分：独立した**開発機能の検証**。Generic Pipelineの正式CURRENT_CORE化や別条件の自動折り動作成立を示すものではない。

## 2. 入力データ

| 対象 | 値 |
|---|---|
| 基準STL | `~/origami_stands/base_up.STL` |
| 基準SHA256 | `1e9e6ee9e120f405a5c751b5e2fdf809f9e95875c8b1ed398a2d06d97827626d` |
| 試験STL | `~/origami_stands/stand_shape_test.STL` |
| 試験SHA256 | `80fd9d4022267fd18114648d4310b335843a9aee292f7c32d0be88286af2d296` |
| 試験STL作成法 | 基準STLのCADローカルX/Z方向を0.8倍、Y方向は不変 |
| 試験STL三角形数 | 3504 |
| ユーザーが観測した基準モデルCollision | 10512頂点、3504三角形 |

## 3. 試験結果

| ID | 試験 | 観測した事実 | 判定 |
|---|---|---|---|
| T01 | 基準STLの準備 | `base_up.STL` のSHA256一致、テスト用ファイル不存在を確認 | PASS |
| T02 | 異なる形状のSTL生成 | X/Zを0.8倍にした別ファイル生成、SHA256が異なる | PASS |
| T03 | Unity Editorから別形状Apply | Consoleに `APPLY PASS`、`stand_shape_test.STL` とSHA256を表示 | PASS |
| T04 | ROS形状の独立確認 | World CollisionObjectは4件。`paper_stand` は10512頂点・3504三角形、ローカル幅X=120 mm/Y=50 mm/Z=120 mm | PASS |
| T05 | Unity MeshFilter／MeshCollider確認 | 両方が `stand_shape_test_80fd9d...` に対応する同一Meshを参照。関連Vacuumコンポーネントは存在 | PASS（動作機能は未検証） |
| T06 | 基準STLへApply | Consoleに `APPLY PASS`、`base_up.STL` のSHA256を表示 | PASS |
| T07 | ROS形状の復元確認 | CollisionObject4件、10512頂点・3504三角形、幅X=150 mm/Y=50 mm/Z=150 mm、`RESTORE PASS` | PASS |
| T08 | 不正SHA256の拒否 | `success=False`、`STL SHA256 mismatch`。要求前後の4つのWorld CollisionObjectのシリアライズ結果が一致 | PASS |
| T09 | Service停止時Unity Apply | ConsoleがService待機タイムアウトによる `APPLY FAILED` を表示 | PASS |
| T10 | 同失敗後のUnity保持 | InspectorでMeshFilterとMeshColliderがともに元の `base_up_1e9e6ee9...` を参照 | PASS |
| T11 | 同失敗後のROS保持 | ユーザーより元モデル維持の確認報告あり。全オブジェクトのバイト列比較までは未実施 | PASS（確認範囲限定） |

**重要な区別：** T08は不正SHA256でServiceが更新前に拒否する試験。T09–T11はServiceが停止している状態の通信失敗試験。**ROSで更新された直後に通信が切れた場合の復旧／ロールバックは未検証。**

## 4. ROS Planning Sceneの基準配置（既存環境）

| 対象 | ROS値 |
|---|---|
| COBOTTA土台上面 | Z=0.022 m |
| `cobotta_base_link` | `world`からのTF Z=0.022 m |
| 紙台上面（現行） | Z=0.107 m |
| 現行高さ差 | 85 mm |
| 実機から得た設計条件 | 86 mm |
| 新方式の目標紙台上面 | **Z=0.108 m（未実装）** |

2026-08-13のGit変更 `92037fb` で、紙台Collisionは厚さ5 mmのBox（中心Z=0.1045 m、上面0.107 m）から実STL（配置Z=0.107 m、上面0.107 m）へ置換。上面高さは維持されている。**既存の107 mmは変更していない。**

## 5. Git保存結果

### ROS（コミット済み）

- Commit: `31777f2` — `Add independent ROS origami stand switching service`
- 6ファイル（`CMakeLists.txt`、`package.xml`、Service定義、Client、Service、シェルラッパー）を追加。
- `moveit.rviz`、Vacuumの未追跡ファイル、バックアップ、`results/stand_manager/` は今回のコミット対象外。

### Unity（コミット済み）

- Commit: `6557a6be` — `Add Unity origami stand switching editor and mesh integration`
- 18ファイル（Stand Manager本体5つと`.meta`、フォルダ`.meta`、`SampleScene.unity`、GUID一致の基準Mesh Assetと`.meta`）を保存。
- 保存SceneのMesh Asset GUID：`3238848bddfb611cb95a9999159f34e3`。
- テスト用Mesh Asset、診断スクリプト、Vacuum関係の未追跡ファイル、IDE生成ファイルはコミット対象外。
- Unity `.meta` とSceneにUnity生成の行末空白警告あり。ファイル自体は編集せずGitへ保存。
- Git post-commit hookが非実行権限のため無視されたという警告あり。コミット自体は成功。

## 6. 未検証・制約（PASSとは区別）

1. ROS更新途中の通信断時の同期・ロールバック、失敗後の完全な整合性復旧。
2. ROSまたはUnityの再起動後の現行モデル再同期。
3. 実機動作中の切り替え防止、実機での衝突安全性。
4. 別形状の紙台に対するVacuum穴検出・紙固定・動作全体の正しさ（コンポーネント存在のみ確認）。
5. 異なるSTLに対する自動上面判定とZ=0.108 mへの位置合わせ。
6. X/Y/回転方向のキャリブレーション。
7. 作品ごとのSTL管理構造、必要に応じた下側 `base.STL` のCollision導入。
8. 復元後のすべてのCollisionObjectの全Pose・バイト列一致（不正SHA256拒否時は確認済み）。

## 7. 次回作業と判断境界

- **システムとして今回完了した範囲：** Unity→ROSのSTL切り替えと形状変更の実証、元STL復元、SHA256拒否、Service停止時のUnity保持、両リポジトリへのGit保存。
- **今回は実装しない：** STL管理方法の変更、Z自動調整、横方向・回転キャリブレーション。研究CatalogのCURRENT_CORE化も行わない。
- 研究方式・安全条件・探索仕様の追加変更時には、内容・理由・選択肢・影響を説明して了承を得てから実装する。

## 8. 証拠の所在と限界

今回の判定根拠は、対話中に提示された端末ログ、Unity Inspector/Consoleの画像、Gitのコミットログ。ログを体系的な自動試験プログラムとしてGit保存したわけではない。`~/catkin_ws/results/stand_manager/` の既存YAML／BINは本試験全体の記録と同一視しない。

入力STLはGit管理外。再現時はSTL原本の配布・保管手順とSHA256確認が必要。
