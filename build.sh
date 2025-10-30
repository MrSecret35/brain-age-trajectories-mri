# === CONFIGURAZIONE ===
USERNAME="gmecca"             
IMAGE_NAME="aging-trajectories"
TAG="latest" 
WANDB_API_KEY="la_tua_chiave_wandb" 

# === PATH ===
DOCKERFILE="Dockerfile"

# === COSTRUISCI E PUSH ===
echo "➡️  Building image..."
docker build -t eidos-service.di.unito.it/${USERNAME}/${IMAGE_NAME}:${TAG} -f ${DOCKERFILE} .

echo "📤 Pushing to registry..."
docker push eidos-service.di.unito.it/${USERNAME}/${IMAGE_NAME}:${TAG}