output "instance_id" {
  value = aws_instance.clickhouse.id
}

output "public_ip" {
  value = aws_instance.clickhouse.public_ip
}

output "availability_zone" {
  value = aws_instance.clickhouse.availability_zone
}

output "ssh_command" {
  description = "SSH in (assumes the private key for var.key_name is in ~/.ssh)."
  value       = "ssh ubuntu@${aws_instance.clickhouse.public_ip}"
}

output "hourly_on_demand_note" {
  description = "Reminder: r7i.xlarge on-demand is ~0.2646 USD/hr in us-west-2 (~193 USD/mo) + gp3 storage. Run terraform destroy when done."
  value       = "instance_type=${var.instance_type} root_gb=${var.root_volume_gb}"
}
