output "instance_id" {
  value = aws_instance.mobilitydb.id
}

output "public_ip" {
  value = aws_instance.mobilitydb.public_ip
}

output "ssh_command" {
  value = "ssh ubuntu@${aws_instance.mobilitydb.public_ip}"
}

output "note" {
  description = "SpotLake MobilityDB native EC2 run. Destroy immediately after measurement."
  value       = "instance_type=${var.instance_type}"
}
