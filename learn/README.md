# 人體姿勢相似搜尋課堂範例

## 上傳示範

登入 PoseRank 後，選擇 submission.zip 上傳。這個 ZIP 最上層只有 query.py 和 features.csv。老師可在「示範上傳」看到平時結果，學生從「評測首頁」提交。範例沒有圖形介面。

## 在自己的電腦執行

在這個資料夾開啟 PowerShell。使用 Python 3.12 和 uv，先從課程網站取得學生版圖片，解壓縮到自己的電腦。請勿再散布課程圖片。若已在課程專案的 Baseline 資料夾內，可直接執行以下指令。

```powershell
uv run --python 3.12 preprocessing.py
```

如果只下載了範例包，請先在這個資料夾執行以下指令建立環境，再把路徑換成自己電腦的圖片資料夾。模型檔須與兩個程式放在一起。

```powershell
uv init --bare --python 3.12
uv add --python 3.12 mediapipe==1.0.1 numpy==2.5.3 pillow==12.3.0
uv run --python 3.12 preprocessing.py "D:\student\images"
uv run --python 3.12 query.py "D:\query.jpg"
```

preprocessing.py 會讀取指定資料夾下的 JPG，以 33 個 3D world landmarks 與 33 個信心值建立 133 欄的 features.csv。未偵測到人體的照片仍保留檔名，特徵留白。預設會重建輸出；若要保留既有向量、只補空白列，請加上 `--merge-empty`。

query.py 讀取查詢圖片並擷取 3D 骨架，以關節位置、關節角度、骨段方向及信心加權的腕／踝上下順序檢索，最多回傳 TOP_K 個檔名。查詢圖片偵測不到人體時回傳空串列；加上 `--scores` 可同時列出距離分數（越低越相似）。`POSERANK_W_ORDER=0` 可關閉上下順序特徵做消融比較。

檢索預設會同時比較左右鏡像姿勢。若要測試保留左右側差異，可在 PowerShell 先設定 `$env:POSERANK_ALLOW_MIRROR="0"`。

修改 query.py 後，記得把新版本與 features.csv 重新打包。別把整個教材包、模型或圖片傳到評測網站。若改變特徵格式，請重新執行前處理。

## PoseRank 網頁介面

在 Miniconda Prompt 啟用課程指定的 `iem_python` 環境，於本資料夾啟動：

```powershell
conda activate iem_python
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

介面支援 JPG、PNG、WebP 上傳、骨架節點開關、相似姿勢排名及距離分數。圖庫預設使用 `images`；若存在 `student/images`，則優先使用該資料夾。公開部署時若沒有 `learn/images`，會改用儲存庫內既有的 `final-1/images`，避免複製整份大型圖庫。

原圖沒有姿勢名稱標註，因此未提供名稱時會顯示「名稱未標註」。若要替圖庫圖片加上姿勢名稱，複製 `pose_labels.example.csv` 為 `pose_labels.csv`，填入圖片檔名與名稱：

```csv
filename,pose_name
example-image.jpg,單手上舉
```

`pose_labels.csv` 只供介面讀取，不會納入 `submission.zip`。

### 公開網址部署

可將 `learn` 設為 Streamlit Community Cloud 的 App root directory，主程式設為 `app.py`，依賴檔為 `requirements.txt`，Python 版本為 3.12。部署前需將程式、模型、特徵表與獲准公開的圖庫放在可供部署服務讀取的位置；本機啟動的網址不會自動成為公開網址。公開部署時，任何訪客都能看到圖庫搜尋結果圖片。
