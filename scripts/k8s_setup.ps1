# Create the local Kubernetes platform: minikube, Kubeflow Trainer v2, Kueue, Katib, KServe
# (with cert-manager), queues, the CPU training and serving runtimes, storage config/credentials and
# the training and inference images.
# Safe to re-run; every step is idempotent.
#   .\scripts\k8s_setup.ps1                 # everything
#   .\scripts\k8s_setup.ps1 -SkipInstall    # only manifests, secret and image
#   .\scripts\k8s_setup.ps1 -SkipImage

param(
    [int]$Cpus = 6,
    [string]$Memory = "5632m",
    [string]$KubernetesVersion = "v1.37.0",
    [string]$TrainerVersion = "v2.4.0",
    [string]$KueueVersion = "v0.21.1",
    [string]$KatibVersion = "v0.19.0",
    [string]$CertManagerVersion = "v1.22.0",
    [string]$KServeVersion = "v0.21.0",
    [string]$Image = "dtp-trainer:0.1.0",
    [string]$InferenceImage = "dtp-inference:0.1.0",
    [switch]$SkipInstall,
    [switch]$SkipImage
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Invoke-Checked([scriptblock]$Command) {
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Command" }
}

$minikubeDir = Join-Path $env:LOCALAPPDATA "Programs\minikube"
if (-not (Get-Command minikube -ErrorAction SilentlyContinue) -and (Test-Path "$minikubeDir\minikube.exe")) {
    $env:Path += ";$minikubeDir"
}

if (-not $SkipInstall) {
    minikube status --format "{{.Host}}" 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Starting minikube ($Cpus CPUs, $Memory, Kubernetes $KubernetesVersion)"
        Invoke-Checked { minikube start --driver=docker --cpus=$Cpus --memory=$Memory `
            --kubernetes-version=$KubernetesVersion --addons=metrics-server }
    }
    Invoke-Checked { kubectl config use-context minikube }

    Write-Host "Installing Kubeflow Trainer $TrainerVersion (controller + JobSet, no other Kubeflow components)"
    Invoke-Checked { kubectl apply --server-side -k "https://github.com/kubeflow/trainer.git/manifests/overlays/manager?ref=$TrainerVersion" }
    Invoke-Checked { kubectl -n kubeflow-system wait deploy --all --for=condition=available --timeout=10m }

    Write-Host "Installing Kueue $KueueVersion"
    Invoke-Checked { kubectl apply --server-side -f "https://github.com/kubernetes-sigs/kueue/releases/download/$KueueVersion/manifests.yaml" }
    Invoke-Checked { kubectl -n kueue-system wait deploy/kueue-controller-manager --for=condition=available --timeout=5m }

    Write-Host "Installing Katib $KatibVersion (standalone control plane: controller, DB manager, MySQL, UI)"
    Invoke-Checked { kubectl apply --server-side -k "github.com/kubeflow/katib.git/manifests/v1beta1/installs/katib-standalone?ref=$KatibVersion" }
    Invoke-Checked { kubectl -n kubeflow wait deploy --all --for=condition=available --timeout=10m }

    Write-Host "Installing cert-manager $CertManagerVersion (webhook certificates for KServe)"
    Invoke-Checked { kubectl apply --server-side -f "https://github.com/cert-manager/cert-manager/releases/download/$CertManagerVersion/cert-manager.yaml" }
    Invoke-Checked { kubectl -n cert-manager wait deploy --all --for=condition=available --timeout=10m }

    Write-Host "Installing KServe $KServeVersion in Standard mode (Deployments + HPA; no Knative, Istio or Ingress)"
    $kserve = "https://github.com/kserve/kserve/releases/download/$KServeVersion"
    kubectl create namespace kserve --dry-run=client -o yaml | kubectl apply -f - | Out-Null
    Invoke-Checked { kubectl apply --server-side -f "$kserve/kserve.yaml" }
    Invoke-Checked { kubectl -n kserve wait deploy --all --for=condition=available --timeout=10m }
    # Stock runtimes; one LLM-only config in v0.21.0 is rejected by its own webhook (template bug).
    kubectl apply --server-side -f "$kserve/kserve-cluster-resources.yaml"
    $config = kubectl get configmap inferenceservice-config -n kserve -o json | ConvertFrom-Json
    $deploy = $config.data.deploy | ConvertFrom-Json
    $deploy.defaultDeploymentMode = "Standard"
    $ingress = $config.data.ingress | ConvertFrom-Json
    $ingress.disableIngressCreation = $true      # no ingress controller here: use port-forward
    $ingress.disableIstioVirtualHost = $true
    $patch = @{ data = @{ deploy = ($deploy | ConvertTo-Json -Compress); ingress = ($ingress | ConvertTo-Json -Compress) } }
    $patchFile = New-TemporaryFile
    $patch | ConvertTo-Json -Compress | Set-Content -Encoding ascii $patchFile
    Invoke-Checked { kubectl patch configmap inferenceservice-config -n kserve --type merge --patch-file $patchFile }
    Remove-Item $patchFile
    # The LLM and local-model-cache controllers are not used; keep their CRDs, stop their pods.
    Invoke-Checked { kubectl scale deploy -n kserve llmisvc-controller-manager kserve-localmodel-controller-manager --replicas=0 }
    Invoke-Checked { kubectl rollout restart deploy/kserve-controller-manager -n kserve }
    Invoke-Checked { kubectl -n kserve rollout status deploy/kserve-controller-manager --timeout=5m }
}

Write-Host "Applying namespace, Kueue queues, storage config and training runtime"
Invoke-Checked { kubectl apply -f kubernetes/ }

. (Join-Path $PSScriptRoot "load_env.ps1") | Out-Null
foreach ($key in "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY") {
    if (-not [Environment]::GetEnvironmentVariable($key)) { throw "$key is not set; see .env.example" }
}
kubectl -n training create secret generic dtp-minio-credentials `
    --from-literal=AWS_ACCESS_KEY_ID=$env:AWS_ACCESS_KEY_ID `
    --from-literal=AWS_SECRET_ACCESS_KEY=$env:AWS_SECRET_ACCESS_KEY `
    --dry-run=client -o yaml | kubectl apply --server-side --force-conflicts -f -
if ($LASTEXITCODE -ne 0) { throw "Could not create the MinIO credentials secret" }

Write-Host "Applying the serving namespace, model-reader service account and KServe runtime"
Invoke-Checked { kubectl apply -f kubernetes/serving/00-namespace.yaml -f kubernetes/serving/10-model-reader.yaml -f kubernetes/serving/20-servingruntime.yaml }
# The storage initializer reads the MinIO endpoint from these annotations.
kubectl -n serving create secret generic dtp-model-storage `
    --from-literal=AWS_ACCESS_KEY_ID=$env:AWS_ACCESS_KEY_ID `
    --from-literal=AWS_SECRET_ACCESS_KEY=$env:AWS_SECRET_ACCESS_KEY `
    --dry-run=client -o yaml |
    kubectl annotate --local -f - -o yaml `
        serving.kserve.io/s3-endpoint=host.minikube.internal:9000 `
        serving.kserve.io/s3-usehttps=0 `
        serving.kserve.io/s3-verifyssl=0 `
        serving.kserve.io/s3-region=us-east-1 |
    kubectl apply --server-side --force-conflicts -f -
if ($LASTEXITCODE -ne 0) { throw "Could not create the model storage secret" }

if (-not $SkipImage) {
    Write-Host "Building $Image and $InferenceImage and loading them into minikube"
    Invoke-Checked { docker build -f docker/trainer.Dockerfile -t $Image . }
    Invoke-Checked { docker build -f docker/inference.Dockerfile -t $InferenceImage . }
    Invoke-Checked { minikube image load $Image }
    Invoke-Checked { minikube image load $InferenceImage }
}

kubectl get clusterqueue,localqueue -A
kubectl get clustertrainingruntime
