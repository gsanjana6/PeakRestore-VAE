# Run the completed Gradio demo in Google Colab

1. Upload `PeakRestore_VAE_Final_Submission.zip` to a Colab runtime and extract it:

```python
!unzip -q -o /content/PeakRestore_VAE_Final_Submission.zip -d /content
```

2. Install project dependencies:

```python
%cd /content/PeakRestore_VAE
%pip -q install -r requirements.txt
```

3. Start the demo from a code cell:

```python
import sys
sys.path.insert(0, '/content/PeakRestore_VAE')
import app
app.app.launch(share=True, debug=False)
```

Colab will print a Gradio public link. Open it in a browser to view the app. Keep the cell running while using the demo. The link is temporary. If you are already in a Colab runtime with the project folder extracted, skip step 1.
