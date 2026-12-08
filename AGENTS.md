# Research project entry

作業前に /home/maeda/research_catalog/CHAT_BOOTSTRAP.md の順序で現在状態を確認する。ファイル配置の入口は /home/maeda/research_catalog/FILE_LAYOUT.md。

- 正規実装と過去の成功結果・試験コードを区別する。
- 調査依頼を実装依頼として扱わない。
- 現行ファイルはGitで履歴管理し、.bak/.before等をソースの隣へ追加しない。
- 未追跡ファイルを正規・不要と自動判定しない。
- 探索条件・安全条件・実機動作を整理作業の一環として変更しない。

## 起動・環境診断に関する作業

- ROS・Unityの起動、通信、環境診断に関する作業時のみ docs/origami_startup/AI_GUIDE.md を参照する。
- 必要なファイル・関数・行範囲に調査対象を限定し、無関係なコードや過去ログの全件取得を避ける。
- 定型確認には通常のコマンドを優先し、報告は変更点・検証結果・異常・未検証事項を中心とする。
