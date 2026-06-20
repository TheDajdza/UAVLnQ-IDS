# UAVLnQ-IDS
Compilation of scripts used to run the UAVLnQ IDS based on Federated Learning
Here is the text formatted as a standard GitHub `README.md` section:

---

## Usage Instructions

To run the model scripts, ensure you have configured the paths pointing to your log directories.

### Prerequisites & Execution

* **Network Data Models:** If you are running models that require network data, you must first generate the dataset by executing:
```bash
python extract_and_fuse.py

```


* **IDS Prototypes:** Before running any IDS prototype scripts, you must initialize a UAVLnQ mission. You can do this manually or by using the provided initialization script:
```bash
python init.py

```


* **Final IDS Execution:** To execute the final IDS, run the following script exclusively:
```bash
python init_2.py

```
