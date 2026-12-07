from pathlib import Path
from flask import Flask, jsonify, render_template, request, send_from_directory

from src.inference import TrafficFlowService

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

service = TrafficFlowService()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/outputs/<path:filename>")
def output_artifact(filename: str):
    return send_from_directory(str(OUTPUT_DIR), filename)


@app.route("/api/overview")
def api_overview():
    return jsonify(service.get_overview())


@app.route("/api/predictions")
def api_predictions():
    start = request.args.get("start")
    end = request.args.get("end")
    limit = request.args.get("limit", default=240, type=int)
    offset = request.args.get("offset", default=0, type=int)
    min_err = request.args.get("min_abs_error", default=None, type=float)
    max_err = request.args.get("max_abs_error", default=None, type=float)
    sort_by = request.args.get("sort_by", default="date_asc")

    data = service.get_predictions(
        start=start,
        end=end,
        limit=limit,
        offset=offset,
        min_abs_error=min_err,
        max_abs_error=max_err,
        sort_by=sort_by,
    )
    return jsonify(data)


@app.route("/api/sample-window")
def api_sample_window():
    timestamp = request.args.get("timestamp")
    try:
        data = service.get_sample_window(timestamp=timestamp)
        return jsonify(data)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    try:
        result = service.predict(payload)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
