terraform {
  backend "s3" {
    bucket              = "credit-risk-tfstate-396878495367"
    key                 = "storage/terraform.tfstate"
    region              = "eu-north-1"
    encrypt             = true
    use_lockfile        = true
    allowed_account_ids = ["396878495367"]
  }
}
