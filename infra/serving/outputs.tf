output "instance_id" {
  description = "EC2 inference instance ID for SSM deployment"
  value       = aws_instance.serving.id
}

output "instance_public_ip" {
  description = "Public IPv4 used for outbound connectivity (no inbound SG rules)"
  value       = aws_instance.serving.public_ip
}

output "instance_profile_name" {
  description = "Instance profile attached to the inference instance"
  value       = aws_iam_instance_profile.serving.name
}

output "vpc_id" {
  description = "Serving VPC ID"
  value       = aws_vpc.serving.id
}
