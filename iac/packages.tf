# Stage role-specific source trees from src/vivace_olap and zip them.
# Requires `uv` on the machine running terraform (https://docs.astral.sh/uv/).

data "external" "serverless_olap_packages" {
  program = ["bash", "-c", <<-EOF
    cd "${path.module}/.." && \
    PYTHONPATH=src uv run python -m vivace_olap.packaging.build_lambda_package \
      --output-root "${abspath(path.module)}/.terraform/serverless_olap" \
      --terraform-json
  EOF
  ]
}

data "archive_file" "serverless_olap_coordinator" {
  type        = "zip"
  source_dir  = data.external.serverless_olap_packages.result.coordinator_dir
  output_path = "${path.module}/serverless_olap_coordinator.zip"
}

data "archive_file" "serverless_olap_worker" {
  type        = "zip"
  source_dir  = data.external.serverless_olap_packages.result.worker_dir
  output_path = "${path.module}/serverless_olap_worker.zip"
}

data "archive_file" "serverless_olap_merge" {
  type        = "zip"
  source_dir  = data.external.serverless_olap_packages.result.merge_dir
  output_path = "${path.module}/serverless_olap_merge.zip"
}
