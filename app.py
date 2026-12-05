import hmac
import os
import secrets
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from model import CITIES, FEATURES, LIMITS, REPAIRS, ROOT, WIDTH, load_model, predict, validate

MESSAGES = {400:"Не удалось прочитать JSON.",401:"Проверьте логин и пароль.",
            413:"Размер запроса превышает лимит.",422:"Некорректные параметры.",
            503:"Модель пока недоступна.",500:"Внутренняя ошибка сервиса."}

def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_BODY_BYTES",8192))
    user = os.getenv("API_USER","student")
    password = os.getenv("API_SECRET") or secrets.token_urlsafe(16)
    if not os.getenv("API_SECRET"):
        print(f"Локальный демодоступ: {user} / {password}", flush=True)
    try:
        runtime = load_model(os.getenv("MODEL_PATH") or ROOT / "artifacts/price.pt")
    except Exception:
        app.logger.exception("Ошибка загрузки модели")
        runtime = None

    def error(code, message=None):
        response = jsonify(error={"code":code,"message":message or MESSAGES.get(code,"Ошибка запроса.")})
        response.status_code = code
        if code == 401:
            response.headers["WWW-Authenticate"] = 'Basic realm="Apartment API", charset="UTF-8"'
        return response

    @app.errorhandler(HTTPException)
    def http_error(exc):
        return error(exc.code)

    @app.errorhandler(Exception)
    def unexpected(exc):
        app.logger.exception("Ошибка обработки запроса")
        return error(500)

    @app.get("/")
    def index():
        return render_template("index.html",cities=CITIES,repairs=REPAIRS,limits=LIMITS,username=user)

    @app.get("/info")
    def info():
        return jsonify(target="real_price",currency="RUB",task="regression",input_size=len(FEATURES),
                       network_input_size=WIDTH,fields=FEATURES,cities=CITIES,repairs=REPAIRS,
                       limits=LIMITS,ready=runtime is not None,nominal_coverage=.90)

    @app.post("/predict")
    def estimate():
        auth = request.authorization
        if not auth or auth.type.lower() != "basic":
            return error(401)
        user_ok = hmac.compare_digest((auth.username or "").encode(),user.encode())
        pass_ok = hmac.compare_digest((auth.password or "").encode(),password.encode())
        if not (user_ok and pass_ok):
            return error(401)
        if not request.is_json:
            return error(400,"Передайте JSON с Content-Type: application/json.")
        row = request.get_json()
        try:
            validate(row)
        except ValueError as exc:
            return error(422,str(exc))
        if runtime is None:
            return error(503)
        return jsonify(predict(*runtime,row))
    return app

if __name__ == "__main__":
    from waitress import serve
    host = os.getenv("HOST","127.0.0.1")
    port = int(os.getenv("PORT","8000"))
    app = create_app()
    print(f"Откройте http://{host}:{port}",flush=True)
    serve(app,host=host,port=port)
