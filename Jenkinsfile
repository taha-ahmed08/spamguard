pipeline {
    agent any

    options {
        skipDefaultCheckout()
        disableConcurrentBuilds()
    }

    triggers {
        pollSCM('H/2 * * * *')
    }

    environment {
        IMAGE_NAME = 'spamguard-api'
        CONTAINER_NAME = 'spamguard-api'
        MLFLOW_URI = 'http://host.docker.internal:5002'
    }

    stages {

        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Build Docker Image') {
            steps {
                sh '''
                    docker build \
                        -t $IMAGE_NAME:$BUILD_NUMBER .
                '''
            }
        }

        stage('Run Automated Tests') {
            steps {
                sh '''
                    docker run --rm \
                        -e MLFLOW_TRACKING_URI=$MLFLOW_URI \
                        $IMAGE_NAME:$BUILD_NUMBER \
                        python -m pytest tests/test_api.py -v
                '''
            }
        }

        stage('Deploy API') {
            steps {
                sh '''
                    docker rm -f $CONTAINER_NAME || true

                    docker run -d \
                        --name $CONTAINER_NAME \
                        -p 127.0.0.1:8000:8000 \
                        -e MLFLOW_TRACKING_URI=$MLFLOW_URI \
                        --restart unless-stopped \
                        $IMAGE_NAME:$BUILD_NUMBER
                '''
            }
        }

        stage('Verify Deployment') {
            steps {
                retry(10) {
                    sleep time: 3, unit: 'SECONDS'

                    sh '''
                        docker exec $CONTAINER_NAME \
                            python -c "import urllib.request; import json; data = json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)); assert data['status'] == 'healthy'; print(data)"
                    '''
                }
            }
        }
    }

    post {
        success {
            echo 'SpamGuard deployment successful!'
        }

        failure {
            echo 'SpamGuard pipeline failed.'
            sh 'docker logs $CONTAINER_NAME || true'
        }
    }
}